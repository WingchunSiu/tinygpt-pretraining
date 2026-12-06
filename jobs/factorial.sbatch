#!/bin/bash
#SBATCH --account=alvinjin_1630
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm-%x-%j.out
#SBATCH --no-requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load gcc/13.3.0 python/3.11.9 cuda/12.4.0
source "${CARC_VENV:?}/bin/activate"
export OMP_NUM_THREADS=2
export HF_HOME="${HF_HOME:?}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:?}"
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
mkdir -p "$STUDY_ROOT"
python -m pip freeze > "$STUDY_ROOT/packages-${SLURM_JOB_ID}.txt"
case "$MODE" in
  prepare)
    python -m experiments.validate
    python -m experiments.prepare --output "$STUDY_DATA"
    python -m experiments.validate --data "$STUDY_DATA"
    ;;
  train)
    test -s "$STUDY_DATA/validated.json"
    nvidia-smi
    args=(--data "$STUDY_DATA" --out "$STUDY_ROOT/$ARM" --size "$SIZE" --pool "$POOL")
    if [[ "$ARM" == "124m-100k" ]]; then args+=(--long); fi
    python -m experiments.train "${args[@]}"
    ;;
  benchmark)
    test -s "$STUDY_DATA/validated.json"
    export NCCL_DEBUG=INFO
    nsys --version
    python -m experiments.benchmark_suite --data "$STUDY_DATA/large" --out "$STUDY_ROOT/benchmark"
    ;;
  *) echo "Unknown MODE: $MODE" >&2; exit 2;;
esac
