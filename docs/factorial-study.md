# Approved factorial study and DDP profiling

Approved on 2026-12-04: the user authorized the 16.2M/124M x 10k/100k experiment, continuation of 124M/100k, and short two-GPU benchmark with detailed profiling. Every job uses `alvinjin_1630`.

## Scientific protocol

Four from-scratch trajectories: `16m-10k`, `16m-100k`, `124m-10k`, and `124m-100k`. All have a fixed-budget checkpoint after exactly three small-corpus epochs of full batches. The first three stop there; `124m-100k` continues uninterrupted to three larger-corpus epochs, additionally preserving epoch 1/2/3 checkpoints. Dataset-dependent exact steps/tokens are recorded in `data/protocol.json`.

Use 9,800 versus 98,000 training documents, 1,000 shared validation documents, and 1,000 shared test documents. These are called 10k/100k-scale pools. Stream one pinned Hugging Face source revision, remove exact duplicate documents before assigning splits, and choose the small training set as a seeded random subset of the large training set. Store all document hashes and membership in `documents.jsonl`. No original datasets are overwritten. Exact document uniqueness, shared holdout checksums, file sizes, and membership counts must pass before any GPU jobs start. Near duplicates remain a limitation.

Every arm uses global batch 8, context 512, GPT-2 vocabulary 50,257, learned absolute positions, BF16, AdamW LR 1e-4, betas 0.9/0.95, weight decay 0.1, clipping 1, dropout 0. Initialization seed 1337 is independent of data-order seed 7331; identical initialization hashes within each size pair are asserted. Full batches prevent partial-batch token-count discrepancies. Model sizes are explicitly checked as 16,156,416 and 124,046,592 parameters.

Validate all arms at the same updates through the matched budget, using full common validation data. Primary quality comparisons use the fixed-budget `matched.pt`. `best-matched.pt` uses only the shared validation schedule up to that budget; `best.pt` selects across the whole trajectory. Test scores are descriptive, not selection criteria. Fixed milestones and `last.pt` are retained. Generate five fixed prompts with identical sampling settings from `best.pt`.

The factorial contrasts show effects of model size, document-pool size, and their interaction. The continuation shows gains per additional training token/GPU-hour on fixed data/model. Equal tokens do not mean equal compute across architectures. A shared LR recipe does not estimate independently optimized performance. One training seed per arm supports exploratory conclusions, not robust scaling laws.

## GPU benchmark and detailed profiling

One two-A40, single-node allocation runs 1 GPU/batch 4, 1 GPU/batch 8, and 2 GPUs/batch 4 sequentially. Three timing repeats per configuration rotate order. Each repeat uses 100 warmup and 300 measured steps. CUDA synchronization bounds the timing region; DDP uses the maximum elapsed time across ranks. Timing excludes validation/checkpoints and profiling. Identical initialization within each repeat is recorded. This gives fixed-local-batch speedup/efficiency and fixed-global-batch speedup/GPU cost.

Separate captures use 50 warmup and 20 traced updates for each configuration. Nsight Systems records CUDA kernels/APIs (including NCCL kernels), NVTX regions for data loading, transfers, forward, backward/DDP synchronization, and optimizer, plus OS runtime and CUDA memory allocation activity. CPU sampling/context-switch profiling are disabled to avoid privileged perf requirements. Each capture saves `.nsys-rep` and text kernel/API/memory/NVTX summaries. If Nsight cannot capture on the allocated node, a separate PyTorch CPU/CUDA trace is attempted and the fallback is recorded, not silently labeled an Nsight result.

`nvidia-smi` samples only the two allocated GPUs every 500 ms: utilization, memory-controller activity, memory used/total, power draw, temperature, and clocks. GPU UUIDs, topology, software, per-rank peak allocated/reserved memory, and measurement timestamps are recorded. `gpu-usage-summary.json` aligns samples with unprofiled timing windows. Sampled utilization is not SM occupancy; no claim of hardware-counter occupancy is made. Timings, rather than trace kernel-duration sums, determine speedup because communication and computation may overlap.

Outputs include `timing-summary.json`, `gpu-telemetry.csv`, `gpu-usage-summary.json`, `profile-status.json`, per-rank timing records, and trace reports. Profiling overhead is never included in performance rankings. Per-million-token GPU cost assumes the active device count; actual Slurm allocation cost includes both reserved GPUs throughout the benchmark.

## Jobs and resource caps

| Job | GPU count | Wall cap | GPU-hour cap |
| --- | --- | --- | --- |
| Prepare and CPU integration checks | 0 | 4h | 0 |
| 16.2M/10k matched | 1 A40 | 15m | 0.25 |
| 16.2M/100k matched | 1 A40 | 15m | 0.25 |
| 124M/10k matched | 1 A40 | 30m | 0.5 |
| 124M/100k matched + continuation | 1 A40 | 3h | 3 |
| Repeated scaling benchmark + captures | 2 A40 | 30m | 1 |
| Total | Five GPU jobs + one CPU job | | **5 GPU-hours** |

Expected actual usage is lower than the caps. Independent GPU jobs depend only on successful preparation/validation. No automatic requeue or training retry. The submission script uses an exclusive manifest and flushes each job ID before submitting the next. Jobs execute an isolated source snapshot whose hashes are recorded, so later checkout edits cannot alter queued work.

## Validation and resource reporting

`python -m experiments.validate` runs tiny CPU integration checks for identical initialization, exact token budgets, matching validation schedules, preserved intermediate checkpoints, uninterrupted continuation, and two-process DDP. The CPU preparation job repeats these checks in the cluster's actual PyTorch 2.6 environment before downloading/preparing data. GPU jobs fail early unless BF16/CUDA and validated data are available.

After jobs finish, `python -m experiments.report --root STUDY_ROOT` verifies the factorial controls, computes the interaction contrasts, and saves full Slurm accounting including elapsed seconds, allocated resources, CPU time, MaxRSS and exit states. The submission manifest supplies exact job IDs; its GPU counts multiplied by Slurm elapsed seconds give actual allocated GPU-hours. Run limits are not actual usage.

Nsight reference: https://docs.nvidia.com/nsight-systems/UserGuide/
