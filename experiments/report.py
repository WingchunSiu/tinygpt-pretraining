"""Collect scientific contrasts and exact Slurm resource accounting after completion."""
import argparse
import json
import subprocess
from pathlib import Path

from experiments.common import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    names = ["16m-10k", "16m-100k", "124m-10k", "124m-100k"]
    results = {n: json.loads((root/n/"test-results.json").read_text()) for n in names}
    matched = {n: results[n]["matched"] for n in names}
    tokens = {v["tokens"] for v in matched.values()}
    assert len(tokens) == 1, "Token budgets differ"
    configs = {n: json.loads((root/n/"config.json").read_text()) for n in names}
    for size in ("16m", "124m"):
        assert configs[f"{size}-10k"]["initialization_sha256"] == configs[f"{size}-100k"]["initialization_sha256"]
    for split in ("val", "test"):
        assert len({v["metadata"]["sha256"][split] for v in configs.values()}) == 1
    deltas = {}
    for metric in ("validation_loss", "test_loss"):
        gains = {size: matched[f"{size}-10k"][metric]-matched[f"{size}-100k"][metric]
                 for size in ("16m", "124m")}
        deltas[metric] = {"data_gain": gains, "interaction_large_minus_small": gains["124m"]-gains["16m"]}
    jobs = [json.loads(s) for s in (root/"submission.jsonl").read_text().splitlines()]
    accounting = subprocess.run(["sacct", "-P", "-j", ",".join(j["job_id"] for j in jobs),
        "--format=JobID,JobName,Account,State,ElapsedRaw,AllocCPUS,AllocTRES,TotalCPU,MaxRSS,ExitCode"],
        capture_output=True, text=True)
    (root/"slurm-accounting.txt").write_text(accounting.stdout+accounting.stderr)
    write_json(root/"study-results.json", {"matched": matched, "contrasts": deltas,
        "124m_100k_trajectory": results["124m-100k"],
        "limitations": ["One training seed per arm", "Equal tokens, not equal FLOPs across model sizes",
                        "Shared LR recipe, not separately optimized architectures"]})


if __name__ == "__main__":
    main()
