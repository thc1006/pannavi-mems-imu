#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

TS="$(date +%Y%m%d_%H%M%S)"
MATRIX_ID="mx_4080_aggressive_${TS}"
RUNS_ROOT="runs/research_matrix"
LOG_PATH="${RUNS_ROOT}/${MATRIX_ID}/nohup_4080.out"
SEEDS="42,123,2027,3407,65537,9001,10007,20011,31415,424242"

mkdir -p "${RUNS_ROOT}/${MATRIX_ID}"

echo "[start] matrix_id=${MATRIX_ID}"
echo "[start] log=${LOG_PATH}"
echo "[start] GPU: RTX 4080 16GB"
echo "[start] parallel-jobs=2, parallel-models=mlp"

nohup env TORCHINDUCTOR_CUDAGRAPHS=0 PYTHONPATH=src \
  .venv/bin/python scripts/run_research_matrix.py \
  --matrix-id "${MATRIX_ID}" \
  --datasets euroc,tumvi \
  --models mlp,lstm,tcn \
  --loss-fns mse,huber \
  --physics-modes none,pinn \
  --seeds "${SEEDS}" \
  --schedule-mode pinn_first \
  --resume-skip-complete \
  --parallel-jobs 2 \
  --parallel-models mlp \
  --max-retries 2 \
  --runs-root "${RUNS_ROOT}" \
  >> "${LOG_PATH}" 2>&1 &

BGPID=$!
echo "[background] PID=${BGPID}"
echo "[background] monitor: tail -f ${LOG_PATH}"
echo "[done] launched ${MATRIX_ID}"
