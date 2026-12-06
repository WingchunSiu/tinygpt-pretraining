# Proposed 124M follow-up experiments

Status: historical review draft, superseded by the approved [factorial study](factorial-study.md). The user subsequently approved the 16.2M/124M 2x2, longer 124M/100k trajectory, and profiled two-GPU benchmark. The draft below is retained as design history, not the active submission specification.

## Verified model sizes and existing work

The presentation mixes architectures. Slides 5–8 and the nine-configuration table on slide 14 describe the 124M model; slides 9–10 describe the 16.2M model. Tiny Shakespeare uses 3.3M parameters because its vocabulary is much smaller.

CARC logs directly confirm **124,046,592 parameters**, 12 layers, 12 heads, width 768, vocabulary 50,257, and context 512 for:

| Existing run | Slurm job | Verified result |
| --- | --- | --- |
| One A40, batch 8, LR 1e-4, three epochs | 14997713 | Completed; slide reference, test PPL 162.76 |
| One A40, batch 8, LR 1e-4, five epochs | 15011951 | Completed; test PPL 128.55 |
| Two A40s, batch 4 per GPU, LR 1e-4, three epochs | 15141328 | Completed retry; test PPL 163.8829; validation loss 5.065472 |

The completed retry is newer evidence than the incomplete DDP log described in the deck. Its median total throughput is 46,880.7 tokens/s. The existing one-GPU batch-4 run measures 39,325.5 tokens/s: approximately 1.192x speedup and 59.6% efficiency at fixed local batch. Compared with the one-GPU batch-8 reference (48,087 tokens/s), DDP provides no observed speed advantage at global batch 8. These are separately scheduled runs, not controlled same-node measurements.

The earlier DDP sweep jobs 15021276–15021279 and 15022264–15022266 failed. Do not count them as completed experiments or resubmit the sweep wholesale.

Cluster evidence is under `/home1/jli99757/tinygpt-pretraining/`: `runs/hp27-summary/RESULTS.md`, `runs/ddp27-b4-lr1e4-retry/`, and the original Slurm logs. Both the local and CARC checkouts were pulled with `--ff-only` and are current at `db334e4`. Existing untracked cluster files were preserved.

## Recommended scope: three scientific comparisons, three GPU jobs

Use two training trajectories and one short benchmark allocation. A checkpoint inside the larger-data trajectory supplies an additional comparison without another training run.

| Comparison | Controlled contrast | What it answers |
| --- | --- | --- |
| 1. Data diversity at equal training budget | 10k-scale corpus versus 100k-scale corpus, same number of processed tokens and optimizer updates | Does access to a larger pool of documents help more than repeating the small corpus? |
| 2. Additional training on the larger corpus | Matched-budget checkpoint versus three-epoch endpoint of the SAME 100k trajectory | Does more training improve this 124M model, and where does validation stop improving? |
| 3. GPU scaling | One versus two A40s, same node and matched benchmark lengths | Does DDP improve speed, and does the answer change when global batch is held fixed? |

Comparisons 1 and 2 separate data availability from additional compute. The equal-epoch comparison between the final 10k and 100k models can also be shown, but must be labeled as **more data plus more training compute**.

### Training jobs A and B

- **A:** 124M, 10k-scale training corpus, three epochs, one A40, batch 8.
- **B:** 124M, 100k-scale training corpus, three epochs, one A40, batch 8. Preserve a checkpoint at A's exact token/update budget, then continue the same process to the endpoint. No restart or separate matched-budget training job.
- Shared recipe: learned absolute positions, GPT-2 tokenizer, context 512, BF16, constant LR 1e-4, AdamW betas 0.9/0.95, weight decay 0.1, dropout 0, gradient clipping 1, initialization seed 1337. This is the stable existing reference; do not tune another learning rate simultaneously.
- Give both runs identical initial weights and an explicit independent data-order RNG. Log the initialization hash. This avoids corpus-length-dependent shuffling changing model initialization.
- Use full global batches of 8 in both jobs; discard incomplete training batches consistently. Let `K = 3 * floor(number_of_10k_training_blocks / 8)`. Both matched endpoints process exactly `K * 8 * 512` tokens. With the historical 10k token count, K would be 8,079 and the budget 33,091,584 tokens; compute the actual value from the prepared corpus.
- Validate both trajectories at the same steps up to K, at least once per small-corpus epoch. Continue periodic full validation for B, including every larger-corpus epoch boundary and the endpoint.
- Primary comparison: fixed-budget checkpoint A@K versus B@K. Do not give one arm extra checkpoint-selection opportunities. Report validation-selected checkpoints separately, using an identical candidate schedule within the matched budget.
- Preserve fixed-budget, best-validation, and final checkpoints; log exact cumulative tokens, updates, elapsed training time, GPU-hours, loss, and throughput.

The small rerun costs roughly 15–25 minutes and buys a clean common split, initialization, batch policy, and evaluation schedule. Existing checkpoints remain historical context; they cannot retroactively supply this exact controlled protocol.

### One CPU preprocessing job; one frozen dataset family

Prepare a single pinned source snapshot, with a document manifest and content hashes. Split documents once into approximately 98,000 training, 1,000 validation, and 1,000 test documents. Take a fixed, seeded 9,800-document subset of the larger training pool for the small arm. Use exactly the same validation and test files for A and B.

Check document hashes for train/validation/test overlap and deduplicate exact repeated documents before defining the subsets; record final counts if filtering changes them. Record source revision, tokenizer version, document IDs/hashes, token counts, and binary-file checksums. Near-duplicate removal is outside this limited study and remains a limitation.

Do not independently run the current 10k and 100k preparation commands and assume their holdouts match. Their index-based split boundaries change with corpus size; small-corpus holdouts can enter larger-corpus training. The current CARC checkout has only the prepared 10k corpus, so preprocessing is required. Reuse a suitable existing 100k artifact only if its provenance and split checks pass; no extra download merely for convenience.

### Benchmark job C: short measurements, not another full training run

Request two A40s on one node. Run these configurations sequentially on that allocation, using the same 100k input pipeline, architecture, software, precision, and LR:

| Configuration | GPUs | Batch per GPU | Global batch |
| --- | --- | --- | --- |
| C1 | 1 | 4 | 4 |
| C2 | 1 | 8 | 8 |
| C3 | 2 | 4 | 8 |

Run three short repeats per configuration, each with 100 warmup updates and 300 measured updates. Rotate order between repeats. Reinitialize for each repeat and use identical starting weights across configurations within a repeat. Synchronize CUDA at timing boundaries; measure the slowest rank's elapsed time for DDP. Exclude validation, checkpoint writing, generation, and startup from measured throughput. Report median, range, peak allocated GPU memory, and GPU-hours per million tokens.

- C3/C1: throughput scaling with fixed local batch; global batch doubles.
- C3/C2: speed at fixed global batch; cleaner evidence of whether DDP is worthwhile for this workload.
- C2/C1: hardware batching benefit, without claiming a quality improvement from these short runs.

No perplexity ranking from benchmark jobs and no profiler-based explanation unless profiling is actually performed. Existing training runs already supply the full-run DDP quality comparison.

## Evaluation and interpretation

- Primary quality metrics: full common-validation cross-entropy, and full common-test cross-entropy/perplexity for the predeclared checkpoints. Use validation for selection; never select by test performance.
- Plot validation loss versus cumulative training tokens and versus GPU-hours. Compare training and validation loss on consistent evaluation subsets when discussing overfitting; logging-window training loss alone is weaker evidence.
- Generate continuations for five fixed, varied prompts with identical decoding settings and seeds across the selected checkpoints. Present examples as qualitative evidence, not a generation benchmark or cherry-picked best samples. This is evaluation work inside the training allocations, not a new training job.
- Single training seed per arm is deliberate to limit compute. These are controlled exploratory comparisons, not robust scaling laws. Benchmark timing repeats do not establish robustness to training seeds. Do not automatically launch seed sweeps; consider a paired replication only if the result is ambiguous and a stronger claim is needed.
- A true **model size x data size interaction** needs a controlled 2x2 study including smaller-model runs. It conflicts with the proposed all-124M constraint. Existing 16.2M results can be labeled historical context, but cannot establish that interaction because recipes and budgets differ.
- Do not add RoPE, QK normalization, dropout/weight-decay sweeps, or LR schedules to this batch. The current evidence already covers substantial 124M tuning; these additions would dilute the central questions.

The data/repetition question is motivated by [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264), which studies the value of repeated versus unique data. Its reported outcomes are not predictions for this small project.

## Resource envelope and submission account

| Planned Slurm job | Resources | Wall-time cap | Maximum allocated GPU-hours |
| --- | --- | --- | --- |
| P: shared data preparation | 4 CPUs, no GPU | 4 hours | 0 |
| A: small-corpus controlled reference | 1 A40 | 30 minutes | 0.5 |
| B: larger-corpus trajectory with intermediate checkpoint | 1 A40 | 3 hours | 3.0 |
| C: matched scaling benchmark | 2 A40s on one node | 30 minutes | 1.0 |
| Total | 4 jobs, including CPU preparation | | **4.5 GPU-hours maximum** |

Expected consumption is approximately 2.5–3 GPU-hours, using the observed ~48k tokens/s reference and the historical ~111M-token larger corpus. This is an estimate, excludes queue time, and depends on actual token counts and evaluation overhead. Service units are not identical to GPU-hours.

Use **`--account=alvinjin_1630` explicitly on every submission**, including preprocessing. CARC `myaccount` confirms the signed-in user `jli99757` has this allocation. `alvinjin_1630` is the Slurm billing account, not a request to log in as another person. Existing sweep scripts hard-code `irahbari_1147`; they must not be used unchanged.

The longer data runs use one GPU because the completed fixed-global-batch DDP result did not demonstrate a throughput benefit and roughly doubles GPU consumption. The benchmark will test that conclusion more carefully. The original assignment mentions a full two-GPU 100k run; this economical proposal instead uses full single-GPU 100k training plus a two-GPU 100k benchmark and the existing full 124M 10k DDP run. If a full 124M/100k DDP trajectory is explicitly required, replace job B with a two-GPU, batch-4-per-GPU run, rather than add a duplicate; its cap would increase the total to 7.5 GPU-hours and the training arms would differ in execution mode.

## Implementation required after design approval, before submission

The current trainer does not yet implement all of this protocol. Add explicit data-order RNG, consistent full-batch handling, cumulative-token logs, step-based evaluation, and a preserved intermediate checkpoint without stopping B. Add the shared-split preprocessing and the short timing harness. Verify these changes with a tiny synthetic local run and DDP checks; do not submit production experiments until those checks pass.

Keep current defaults unchanged for old commands. Use fresh output directories and immutable experiment configs, record source/environment/dataset hashes, and create an exclusive submission manifest to prevent duplicate jobs. Preprocessing success is a dependency for A, B, and C; the independent GPU jobs need not depend on each other's training results. Do not launch automatic retries or replacement experiments. Save accepted job IDs immediately.

Approval is pending because the user explicitly asked to evaluate the design before any submission. No GPU or preprocessing jobs have been submitted for this plan.
