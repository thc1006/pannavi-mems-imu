#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
MATRIX_ID="${1:-mx_submission_midhigh_${TS}}"
LOG_DIR="runs/research_matrix/${MATRIX_ID}/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/launch.log"

echo "[$(date -Iseconds)] start matrix: ${MATRIX_ID}" | tee -a "$LOG_FILE"

# Workstation-tuned runtime env (RTX 3090 + i9-13900K)
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Mid-high publication rigor matrix:
# - datasets: EuRoC + TUM-VI
# - models: MLP/LSTM/TCN
# - losses: MSE + Huber
# - physics: none + PINN (MLP+PINN auto-skipped by builder)
# - seeds: 5
# - OOD on/off and temp-stratified metrics are included by pipeline
.venv/bin/python scripts/run_research_matrix.py \
  --matrix-id "$MATRIX_ID" \
  --datasets euroc,tumvi \
  --models mlp,lstm,tcn \
  --loss-fns mse,huber \
  --physics-modes none,pinn \
  --seeds 42,123,3407,2027,65537 \
  --schedule-mode pinn_first \
  --resume-skip-complete \
  --runs-root runs/research_matrix \
  2>&1 | tee -a "$LOG_FILE"

echo "[$(date -Iseconds)] matrix done: ${MATRIX_ID}" | tee -a "$LOG_FILE"
