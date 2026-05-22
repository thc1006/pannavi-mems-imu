#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

TS="$(date +%Y%m%d_%H%M%S)"
MATRIX_ID="${1:-mx_confirmatory_mlptcn10_${TS}}"
RUNS_ROOT="runs/research_matrix"
LOG_PATH="${RUNS_ROOT}/${MATRIX_ID}/nohup_confirmatory_mlptcn10.out"

# Confirmatory seed set (10 seeds) — matching LSTM confirmatory matrix
SEEDS="42,123,2027,3407,65537,9001,10007,20011,31415,424242"

mkdir -p "${RUNS_ROOT}/${MATRIX_ID}"

echo "[start] matrix_id=${MATRIX_ID}"
echo "[start] log=${LOG_PATH}"
echo "[start] GPU: RTX 4080 16GB"
echo "[start] models=mlp,tcn × datasets=euroc,tumvi × loss=mse,huber × physics=none,pinn × 10 seeds = 160 runs"
echo "[start] parallel-jobs=2, parallel-models=mlp,tcn (both lightweight, fit in 16GB)"

# RTX 4080 16GB — both MLP (~85K params) and TCN (~241K params) are lightweight
# parallel-jobs=2 is safe for these models
# TORCHINDUCTOR_CUDAGRAPHS=0 to avoid known instability
nohup env TORCHINDUCTOR_CUDAGRAPHS=0 PYTHONPATH=src \
  .venv/bin/python scripts/run_research_matrix.py \
  --matrix-id "${MATRIX_ID}" \
  --datasets euroc,tumvi \
  --models mlp,tcn \
  --loss-fns mse,huber \
  --physics-modes none,pinn \
  --seeds "${SEEDS}" \
  --schedule-mode pinn_first \
  --resume-skip-complete \
  --parallel-jobs 2 \
  --parallel-models mlp,tcn \
  --max-retries 2 \
  --runs-root "${RUNS_ROOT}" \
  >> "${LOG_PATH}" 2>&1 &

BGPID=$!
echo "[background] PID=${BGPID}"
echo "[background] monitor with: tail -f ${LOG_PATH}"
echo "[done] matrix_id=${MATRIX_ID} launched"
