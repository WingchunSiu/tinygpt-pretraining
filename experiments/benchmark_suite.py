"""Repeat timings, collect telemetry, then capture separate Nsight timelines."""
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from experiments.common import write_json


def run(command, log):
    with open(log, "w") as f:
        return subprocess.run(command, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    # Query only the GPUs granted to this allocation, never the whole node.
    import torch
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    devices = [str(getattr(torch.cuda.get_device_properties(i), "uuid", None) or visible[i])
               for i in range(torch.cuda.device_count())]
    assert len(devices) == 2, devices
    telemetry_file = (root/"gpu-telemetry.csv").open("w")
    telemetry_error = (root/"gpu-telemetry-errors.txt").open("w")
    fields = "timestamp,uuid,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,clocks.mem"
    telemetry = subprocess.Popen(["nvidia-smi", f"--id={','.join(devices)}", f"--query-gpu={fields}",
                                  "--format=csv,nounits", "-lms", "500"], stdout=telemetry_file, stderr=telemetry_error)
    run(["nvidia-smi", "topo", "-m"], root/"topology.txt")
    run(["nvidia-smi", "-q", "-i", ",".join(devices)], root/"hardware.txt")
    if telemetry.poll() is not None:
        raise RuntimeError("GPU telemetry failed; see gpu-telemetry-errors.txt")
    configs = [("1gpu-b4", 1, 4), ("1gpu-b8", 1, 8), ("2gpu-b4", 2, 4)]
    write_json(root/"protocol.json", {"configs": configs, "repeats": 3, "warmup_steps": 100,
        "measured_steps": 300, "devices": devices, "timing_profiler": "none",
        "profile_warmup_steps": 50, "profile_measured_steps": 20})
    def command(gpus, batch, dest, profile="none", seed=1337):
        launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                    f"--nproc_per_node={gpus}", "--max_restarts=0", "--module", "experiments.benchmark"]
        return launcher + ["--data", args.data, "--out", str(dest), "--batch", str(batch),
            "--seed", str(seed), "--warmup", "100" if profile == "none" else "50",
            "--steps", "300" if profile == "none" else "20", "--profile", profile]
    try:
        for repeat in range(3):
            for name, gpus, batch in configs[repeat:] + configs[:repeat]:
                dest = root/f"{name}-repeat{repeat}"
                code = run(command(gpus, batch, dest, seed=1337+repeat), root/f"{dest.name}.log")
                if code:
                    raise RuntimeError(f"Timing failed: {dest}, exit {code}")
        summaries = {}
        for name, gpus, batch in configs:
            results = [json.loads((root/f"{name}-repeat{i}"/"result-rank0.json").read_text()) for i in range(3)]
            rates = [r["tokens_per_second"] for r in results]
            summaries[name] = {"median_tokens_per_second": statistics.median(rates),
                "min_tokens_per_second": min(rates), "max_tokens_per_second": max(rates),
                "gpu_hours_per_million_tokens": gpus*1e6/statistics.median(rates)/3600,
                "results": results}
        speed_local = summaries["2gpu-b4"]["median_tokens_per_second"]/summaries["1gpu-b4"]["median_tokens_per_second"]
        speed_global = summaries["2gpu-b4"]["median_tokens_per_second"]/summaries["1gpu-b8"]["median_tokens_per_second"]
        write_json(root/"timing-summary.json", {"configurations": summaries,
            "fixed_local_batch_speedup": speed_local, "fixed_local_batch_efficiency": speed_local/2,
            "fixed_global_batch_speedup": speed_global, "fixed_global_batch_gpu_cost_ratio": 2/speed_global})
        # Captures are intentionally excluded from performance rankings.
        status = {}
        nsys = shutil.which("nsys")
        if nsys:
            run([nsys, "--version"], root/"nsys-version.txt")
        for name, gpus, batch in configs:
            dest = root/f"{name}-nsys"
            success = False
            if nsys:
                nsys_command = [nsys, "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                    "--cpuctxsw=none", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                    "--cuda-memory-usage=true", "--force-overwrite=false", "-o", str(dest)]
                code = run(nsys_command + command(gpus, batch, dest, "nsys"), root/f"{name}-nsys.log")
                success = code == 0 and dest.with_suffix(".nsys-rep").exists()
                status[name] = {"nsys_exit": code, "nsys_report": success}
                if success:
                    run([nsys, "stats", "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum",
                         str(dest.with_suffix(".nsys-rep"))], root/f"{name}-nsys-stats.txt")
            if not success:
                dest = root/f"{name}-torch-profile"
                code = run(command(gpus, batch, dest, "torch"), root/f"{name}-torch-profile.log")
                status.setdefault(name, {}).update(torch_profile_exit=code,
                                                   torch_profile=code == 0)
                if code:
                    write_json(root/"profile-status.json", status)
                    raise RuntimeError(f"Both tracing methods unavailable for {name}")
        write_json(root/"profile-status.json", status)
        write_json(root/"complete.json", {"finished_unix": time.time(), "profiling": status})
    finally:
        telemetry.terminate()
        telemetry.wait(timeout=10)
        telemetry_file.close()
        telemetry_error.close()
    # Summarize only unprofiled measurement windows; keep both active and idle GPUs.
    samples = []
    with (root/"gpu-telemetry.csv").open() as f:
        for raw in csv.DictReader(f):
            row = {k.strip(): v.strip() for k, v in raw.items()}
            try:
                row["time_ns"] = int(datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").timestamp()*1e9)
            except (KeyError, ValueError):
                continue
            samples.append(row)
    usage = {}
    for name, gpus, _ in configs:
        usage[name] = []
        for repeat in range(3):
            result = json.loads((root/f"{name}-repeat{repeat}"/"result-rank0.json").read_text())
            window = [r for r in samples if result["start_time_ns"] <= r["time_ns"] <= result["end_time_ns"]]
            per_gpu = {}
            for uuid in devices:
                rows = [r for r in window if r["uuid"] == uuid]
                means = {}
                for key in ("utilization.gpu [%]", "utilization.memory [%]", "memory.used [MiB]", "power.draw [W]", "clocks.current.sm [MHz]"):
                    values = []
                    for row in rows:
                        try:
                            values.append(float(row[key]))
                        except (KeyError, ValueError):
                            pass
                    means[key] = statistics.mean(values) if values else None
                per_gpu[uuid] = {"samples": len(rows), "means": means}
            usage[name].append({"repeat": repeat, "per_gpu": per_gpu})
    write_json(root/"gpu-usage-summary.json", {"windows": usage,
        "note": "nvidia-smi utilization is sampled device activity, not SM occupancy. Raw CSV retained. "
                "GPU-hours/token in timing summary counts active GPUs; this benchmark allocation reserves two throughout."})


if __name__ == "__main__":
    main()
