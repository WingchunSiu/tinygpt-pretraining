"""Collect sweep results without loading weights; rank only by validation loss."""

import csv
import json
import math
import statistics
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    root = Path.cwd()
    output = root / "runs/ddp28extra-summary"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "runs/ddp28extra-manifest.jsonl"
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    references = [
        {"tag": "original-lr6e4-b4", "job_id": "14988290",
         "config": {"RUN_DIR": "runs/owt10k-gpt2-small"}},
        {"tag": "lr1e4-b4", "job_id": "14992930",
         "config": {"RUN_DIR": "runs/owt10k-gpt2-lr1e4"}},
        {"tag": "reference-b8", "job_id": "14997713",
         "config": {"RUN_DIR": "runs/owt10k-gpt2-lr1e4-b8"}},
    ]
    references.append({"tag": "DDP-reference-b8", "job_id": "15021277",
                       "config": {"RUN_DIR": "runs/ddp27-b8-lr1e4"}})
    entries = references + manifest
    job_ids = ",".join(entry["job_id"] for entry in entries)
    accounting = subprocess.run(
        ["sacct", "-X", "-j", job_ids, "--noheader", "--parsable2",
         "--format=JobIDRaw,State,ElapsedRaw,Account,ExitCode"],
        text=True, capture_output=True,
    )
    (output / "slurm-accounting.txt").write_text(accounting.stdout + accounting.stderr)
    states = {}
    for line in accounting.stdout.splitlines():
        fields = line.split("|")
        if len(fields) >= 5:
            states[fields[0]] = fields[1:5]

    rows = []
    histories = {}
    for entry in entries:
        directory = root / entry["config"]["RUN_DIR"]
        records = []
        metrics = directory / "metrics.jsonl"
        if metrics.exists():
            for line in metrics.read_text().splitlines():
                if line.strip():
                    records.append(json.loads(line))
        training = [r for r in records if r["type"] == "train"]
        validation = [r for r in records if r["type"] == "validation"]
        finite = [r for r in validation if math.isfinite(r["loss"])]
        best = min(finite, key=lambda r: r["loss"]) if finite else {}
        throughput = [r["tokens_per_second"] for r in training[1:]
                      if math.isfinite(r["tokens_per_second"])]
        test_best = read_json(directory / "test-results-best.json")
        test_last = read_json(directory / "test-results-last.json")
        state, elapsed, account, exit_code = states.get(
            entry["job_id"], ["UNKNOWN", "0", "", ""]
        )
        row = {
            "run": entry["tag"], "job_id": entry["job_id"], "state": state,
            "account": account, "exit_code": exit_code,
            "elapsed_seconds": int(elapsed or 0),
            "epochs_evaluated": len(validation),
            "world_size": training[-1].get("world_size", "") if training else "",
            "ddp_verified": read_json(directory / "ddp-verification.json").get("world_size") == 2,
            "best_epoch": best.get("epoch", ""),
            "best_validation_loss": best.get("loss", ""),
            "final_validation_loss": validation[-1]["loss"] if validation else "",
            "final_training_window_loss": training[-1]["loss"] if training else "",
            "test_perplexity_best": test_best.get("perplexity", ""),
            "test_perplexity_last": test_last.get("perplexity", ""),
            "median_tokens_per_second": statistics.median(throughput) if throughput else "",
            "nonfinite_loss_records": sum(not math.isfinite(r["loss"]) for r in records),
            "run_dir": entry["config"]["RUN_DIR"],
        }
        rows.append(row)
        histories[row["run"]] = validation

    with (output / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")

    # An unchanged reference remains eligible: a sweep need not beat it.
    candidates = [r for r in rows if r["run"] not in
                  {"original-lr6e4-b4", "lr1e4-b4"}
                  and r["state"] == "COMPLETED"
                  and r["best_validation_loss"] != ""
                  and not r["nonfinite_loss_records"]
                  and (r["run"] == "reference-b8" or r["ddp_verified"])]
    winner = min(candidates, key=lambda r: r["best_validation_loss"]) if candidates else None
    new_ids = {r["job_id"] for r in manifest}
    new_hours = sum(r["elapsed_seconds"] for r in rows if r["job_id"] in new_ids) * 2 / 3600

    def number(value, places=4):
        return f"{value:.{places}f}" if isinstance(value, (int, float)) else "-"

    report = [
        "# Hyperparameter sweep results", "",
        f"Generated {datetime.now(timezone.utc).isoformat()}.", "",
        "Three additional two-A40 DDP jobs were capped at 30 minutes each (3 GPU-hours total).",
        f"Recorded elapsed time for new jobs: **{new_hours:.4f} A40 GPU-hours**.",
        "Scheduling wait is excluded. Elapsed job time includes evaluation and plotting.", "",
        "The reference uses LR 1e-4, batch 8, three epochs, dropout 0, and weight decay 0.1.",
        "All new runs use DDP world size 2 and train from scratch for three epochs. All new runs use batch 8 per GPU and global batch 16. Each changes one parameter relative to DDP-reference-b8.", "",
        "| Run | Job | State | Best epoch | Best val loss | Best test PPL | Median tokens/s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        report.append(
            f"| {row['run']} | {row['job_id']} | {row['state']} | {row['best_epoch']} | "
            f"{number(row['best_validation_loss'])} | {number(row['test_perplexity_best'], 2)} | "
            f"{number(row['median_tokens_per_second'], 0)} |"
        )
    if winner:
        report += ["", f"Selected by validation loss: **{winner['run']}**, "
                   f"epoch {winner['best_epoch']}, loss {winner['best_validation_loss']:.6f}.",
                   "Test results did not determine this selection."]
    report += ["", "## Interpretation limits", "",
               "- Single-seed exploratory results do not establish robustness across seeds.",
               "- Larger batches change optimizer-update count at a fixed token budget.",
               "- DDP-reference-b8 is the direct control with the same world size, batch, data and epoch count as the new runs.",
               "- The distributed sampler pads one training block per epoch for this dataset.",
               "- New learning rates are 7.5e-5 and 1.5e-4; the regularization run changes weight decay from 0.1 to 0.05.",
               "- Training losses are logging-window means; validation losses are full-split evaluations.",
               "- Throughput excludes the first startup record, matching the existing protocol.",
               "- Test perplexities are descriptive; all selection uses validation loss.",
               "- A lower perplexity does not establish coherent text generation.", ""]
    (output / "RESULTS.md").write_text("\n".join(report))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 6))
    for row in rows[2:]:
        points = histories[row["run"]]
        if points:
            axis.plot([r["epoch"] for r in points], [r["loss"] for r in points],
                      marker="o", label=row["run"])
    axis.set(xlabel="Epoch (same data per epoch)", ylabel="Full validation cross-entropy",
             title="Hyperparameter sweep: validation history")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "validation-by-epoch.png", dpi=170)
    plt.close(figure)

    complete = [r for r in rows[2:] if r["best_validation_loss"] != ""
                and r["median_tokens_per_second"] != ""]
    if complete:
        figure, axis = plt.subplots(figsize=(10, 6))
        for i, row in enumerate(complete):
            x = row["median_tokens_per_second"] / 1000
            y = row["best_validation_loss"]
            axis.scatter(x, y, s=65)
            axis.annotate(row["run"], (x, y), xytext=(6, 8 if i % 2 else -13),
                          textcoords="offset points", fontsize=9)
        axis.set(xlabel="Median training throughput (thousand tokens/s)",
                 ylabel="Best full validation cross-entropy (lower is better)",
                 title="Quality and total training throughput: three epochs")
        axis.margins(x=0.2, y=0.2)
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / "quality-vs-throughput.png", dpi=170)
        plt.close(figure)

    archive_path = root / "runs/ddp28extra-sweep-evidence.tar.gz"
    def exclude_weights(info):
        return None if info.name.endswith((".pt", ".bin")) else info

    with tarfile.open(archive_path, "w:gz") as archive:
        for path in [manifest_path, output, root / "jobs/ddp-hyperparameter-sweep.sbatch",
                     root / "jobs/submit-additional-ddp-sweep.py", Path(__file__).resolve()]:
            archive.add(path, arcname=str(path.relative_to(root)), filter=exclude_weights)
        for entry in entries:
            path = root / entry["config"]["RUN_DIR"]
            if path.exists():
                archive.add(path, arcname=str(path.relative_to(root)), filter=exclude_weights)
        for path in root.glob("slurm-ddp28extra-*.out"):
            archive.add(path, arcname=path.name)
    print((output / "RESULTS.md").read_text(), flush=True)
    print(f"Evidence archive: {archive_path}", flush=True)


if __name__ == "__main__":
    main()
