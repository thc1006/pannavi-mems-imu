#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
MATRIX_ID="${1:-mx_submission_midhigh_${TS}}"
QUEUE_LOG="runs/research_matrix/${MATRIX_ID}/queue_wait.log"
mkdir -p "$(dirname "$QUEUE_LOG")"

echo "[$(date -Iseconds)] queue start, waiting current PINN retry to finish..." | tee -a "$QUEUE_LOG"

while pgrep -f "scripts/cross_validate_tumvi.py --config runs/research_matrix/matrix_configs/mx_lstm_pinn24_20260215_125851" >/dev/null; do
  echo "[$(date -Iseconds)] current PINN retry still running" >> "$QUEUE_LOG"
  sleep 30
done

echo "[$(date -Iseconds)] current PINN retry finished, launching ${MATRIX_ID}" | tee -a "$QUEUE_LOG"
nohup bash scripts/start_submission_midhigh_matrix.sh "$MATRIX_ID" \
  > "runs/research_matrix/${MATRIX_ID}/nohup.out" 2>&1 &

echo "[$(date -Iseconds)] launched background pid=$! matrix_id=${MATRIX_ID}" | tee -a "$QUEUE_LOG"
echo "matrix_id=${MATRIX_ID}"
