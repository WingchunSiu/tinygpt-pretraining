# CARC submission record — 2026-12-04

All six jobs were accepted under **alvinjin_1630**, submitted by `jli99757`. GPU jobs depend on successful CPU preparation and validation via `afterok:15608534`, with invalid dependencies cancelled and automatic requeue disabled.

| Job ID | Purpose | GPU request | Time limit |
| --- | --- | --- | --- |
| 15608534 | CPU integration checks and shared dataset preparation | None | 4h |
| 15608535 | 16.2M / 10k matched budget | 1 A40 | 15m |
| 15608536 | 16.2M / 100k matched budget | 1 A40 | 15m |
| 15608537 | 124M / 10k matched budget | 1 A40 | 30m |
| 15608538 | 124M / 100k matched checkpoint plus three-epoch continuation | 1 A40 | 3h |
| 15608539 | Repeated one-/two-GPU benchmark and detailed profiling | 2 A40s, one node | 30m |

Source revision: `3170476df267811d29c410fe18374f0627387b46`, branch `codex/factorial-study-20261204`.

Isolated CARC source: `/project2/alvinjin_1630/jli99757/tinygpt-factorial-source-3170476`.

Output root: `/project2/alvinjin_1630/jli99757/tinygpt-factorial-20261204`.

The output root contains the exact submission commands in `submission.jsonl` and all source hashes in `source-hashes.json`. The source directory contains `slurm-fx-*-JOB_ID.out`. Each job writes a package-version record to the output root. Neither earlier experiment data nor the remote main checkout was overwritten.

Verification at submission: all six account fields were `alvinjin_1630`; preparation was running on `a02-08`; all five GPU jobs were pending on the preparation dependency. Benchmark resource checks confirmed two A40s and a 30-minute limit. This records submission/startup, not successful training completion.

The local CPU integration checks passed before submission. The preparation job repeats them using CARC's environment, and GPU work is gated on success. Combined GPU allocation cap: **5 GPU-hours**, excluding the CPU job and queue wait.

Detailed scientific and profiling protocol: [factorial-study.md](factorial-study.md).

After completion, from the isolated source directory:

```bash
module load gcc/13.3.0 python/3.11.9 cuda/12.4.0
source /home1/jli99757/tinygpt-pretraining/.venv-carc/bin/activate
python -m experiments.report --root /project2/alvinjin_1630/jli99757/tinygpt-factorial-20261204
```

This saves the factorial contrasts and actual Slurm resource accounting. Benchmark traces, sampled utilization/power/memory, and speedup/cost summaries are produced by job 15608539 itself.
