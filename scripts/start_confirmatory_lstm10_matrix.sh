#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

TS="$(date +%Y%m%d_%H%M%S)"
MATRIX_ID="${1:-mx_confirmatory_lstm10_${TS}}"
RUNS_ROOT="runs/research_matrix"
LOG_PATH="${RUNS_ROOT}/${MATRIX_ID}/nohup_confirmatory_lstm10.out"

# Confirmatory seed set (10 seeds)
SEEDS="42,123,2027,3407,65537,9001,10007,20011,31415,424242"

mkdir -p "${RUNS_ROOT}/${MATRIX_ID}"

echo "[start] matrix_id=${MATRIX_ID}"
echo "[start] log=${LOG_PATH}"

# Conservative settings for single-RTX3090 workstation:
# - parallel-jobs=1 for LSTM (GPU memory-intensive, 3 parallel causes OOM/thrashing)
# - max-retries=2 for runtime resilience
# - cudagraphs disabled due to known instability in this workstation profile
# - nohup for session disconnect resilience
nohup env TORCHINDUCTOR_CUDAGRAPHS=0 PYTHONPATH=src \
  .venv/bin/python scripts/run_research_matrix.py \
  --matrix-id "${MATRIX_ID}" \
  --datasets euroc,tumvi \
  --models lstm \
  --loss-fns mse,huber \
  --physics-modes none,pinn \
  --seeds "${SEEDS}" \
  --schedule-mode pinn_first \
  --resume-skip-complete \
  --parallel-jobs 1 \
  --max-retries 2 \
  --runs-root "${RUNS_ROOT}" \
  >> "${LOG_PATH}" 2>&1 &

BGPID=$!
echo "[background] PID=${BGPID}"
echo "[background] monitor with: tail -f ${LOG_PATH}"
echo "[done] matrix_id=${MATRIX_ID} launched"
