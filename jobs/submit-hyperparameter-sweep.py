"""Submit a fixed six-job, at-most-4.5-A40-hour sweep; dry-run by default."""

import argparse
import json
import subprocess
from pathlib import Path


RUNS = [
    ("lr5e5", {"RUN_LR": "5e-5"}),
    ("lr2e4", {"RUN_LR": "2e-4"}),
    ("b16", {"RUN_BATCH": "16"}),
    ("wd001", {"RUN_WEIGHT_DECAY": "0.01"}),
    ("drop01", {"RUN_DROPOUT": "0.1"}),
    ("epochs5", {"RUN_EPOCHS": "5"}),
]
DEFAULTS = {
    "RUN_LR": "1e-4",
    "RUN_BATCH": "8",
    "RUN_EPOCHS": "3",
    "RUN_WEIGHT_DECAY": "0.1",
    "RUN_DROPOUT": "0.0",
    "RUN_MAX_ITERS": "",
    "DATA_DIR": "data/openwebtext-10k",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-job", default="0", help="Preceding job ID, or 0 to start now")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if not args.after_job.isdigit():
        parser.error("--after-job must be a numeric Slurm job ID")
    batch_file = Path("jobs/hyperparameter-sweep.sbatch")
    manifest = Path("runs/hp27-manifest.jsonl")
    if not batch_file.is_file():
        parser.error("Run from the repository root with the sweep script installed")
    if manifest.exists():
        parser.error("Manifest exists; inspect submitted jobs instead of resubmitting")

    planned = []
    for tag, changes in RUNS:
        config = {**DEFAULTS, **changes, "RUN_DIR": f"runs/hp27-{tag}"}
        if Path(config["RUN_DIR"]).exists():
            parser.error(f"Output directory already exists: {config['RUN_DIR']}")
        planned.append({"tag": tag, "config": config, "changed": changes})
    print(json.dumps({"new_jobs": len(planned), "max_gpu_hours": 4.5,
                      "initial_dependency": args.after_job, "runs": planned}),
          flush=True)
    if not args.submit:
        return

    # Exclusive creation prevents accidental duplicate sweeps. Each accepted
    # job ID is flushed before another sbatch call, preserving partial progress.
    manifest.parent.mkdir(parents=True, exist_ok=True)
    previous = args.after_job
    with manifest.open("x") as output:
        for record in planned:
            exports = "ALL," + ",".join(
                f"{key}={value}" for key, value in record["config"].items()
            )
            command = [
                "sbatch", "--parsable", "--no-requeue", "--nodes=1", "--ntasks=1",
                "--account=irahbari_1147",
                "--gpus-per-task=a40:1", "--time=00:45:00",
                f"--job-name=hp27-{record['tag']}",
                "--kill-on-invalid-dep=yes",
                f"--export={exports}", str(batch_file),
            ]
            if previous != "0":
                command.insert(-1, f"--dependency=afterany:{previous}")
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise SystemExit(f"Submission failed; inspect partial manifest: {result.stderr}")
            job_id = result.stdout.strip().split(";")[0]
            if not job_id.isdigit():
                raise SystemExit(f"Unexpected sbatch output; inspect squeue: {result.stdout}")
            record.update(job_id=job_id, after_job=previous, max_gpu_hours=0.75)
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(json.dumps(record), flush=True)
            previous = job_id


if __name__ == "__main__":
    main()
