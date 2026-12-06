"""Submit exactly one preparation job, four factorial arms, and one benchmark."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study-root", required=True)
    p.add_argument("--venv", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    root = Path(args.study_root).resolve()
    source = Path.cwd()
    shared = {"STUDY_ROOT": str(root), "STUDY_DATA": str(root/"data"),
              "CARC_VENV": str(Path(args.venv).resolve()),
              "HF_HOME": str(Path(args.cache_root).resolve()/"huggingface"),
              "TIKTOKEN_CACHE_DIR": str(Path(args.cache_root).resolve()/"tiktoken")}
    specs = [
        ("prepare", "main", 0, "04:00:00", 4, "16G", {"MODE": "prepare"}),
        ("16m-10k", "gpu", 1, "00:15:00", 4, "32G", {"MODE": "train", "ARM": "16m-10k", "SIZE": "16m", "POOL": "small"}),
        ("16m-100k", "gpu", 1, "00:15:00", 4, "32G", {"MODE": "train", "ARM": "16m-100k", "SIZE": "16m", "POOL": "large"}),
        ("124m-10k", "gpu", 1, "00:30:00", 4, "32G", {"MODE": "train", "ARM": "124m-10k", "SIZE": "124m", "POOL": "small"}),
        ("124m-100k", "gpu", 1, "03:00:00", 4, "32G", {"MODE": "train", "ARM": "124m-100k", "SIZE": "124m", "POOL": "large"}),
        ("benchmark", "gpu", 2, "00:30:00", 8, "64G", {"MODE": "benchmark"}),
    ]
    print(json.dumps({"account": "alvinjin_1630", "maximum_gpu_hours": 5.0, "specs": specs,
                      "study_root": str(root)}, indent=2), flush=True)
    if not args.submit:
        return
    root.mkdir(parents=True, exist_ok=True)
    # Exclusive manifest creation is the duplicate-submission guard.
    with (root/"submission.jsonl").open("x") as manifest:
        hashes = {str(f.relative_to(source)): hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in source.rglob("*") if f.is_file() and f.suffix in (".py", ".sbatch", ".md")}
        (root/"source-hashes.json").write_text(json.dumps(hashes, indent=2)+"\n")
        prep = None
        for name, partition, gpus, limit, cpus, mem, env in specs:
            command = ["sbatch", "--parsable", "--account=alvinjin_1630", f"--partition={partition}",
                f"--job-name=fx-{name}", f"--time={limit}", f"--cpus-per-task={cpus}", f"--mem={mem}",
                "--nodes=1", "--ntasks=1", "--no-requeue", "--kill-on-invalid-dep=yes",
                "--export=ALL," + ",".join(f"{k}={v}" for k,v in {**shared, **env}.items())]
            if gpus:
                command.append(f"--gpus-per-task=a40:{gpus}")
            if prep:
                command.append(f"--dependency=afterok:{prep}")
            command.append("jobs/factorial.sbatch")
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(f"Submission stopped; preserve partial manifest: {result.stderr}")
            job = result.stdout.strip().split(";")[0]
            if not job.isdigit():
                raise RuntimeError(f"Unexpected response; inspect queue before retry: {result.stdout}")
            record = {"name": name, "job_id": job, "account": "alvinjin_1630", "gpus": gpus,
                      "time_limit": limit, "dependency": prep, "command": command}
            manifest.write(json.dumps(record)+"\n")
            manifest.flush()
            os.fsync(manifest.fileno())
            print(json.dumps({"name": name, "job_id": job}), flush=True)
            if prep is None:
                prep = job


if __name__ == "__main__":
    main()
