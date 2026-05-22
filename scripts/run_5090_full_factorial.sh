#!/usr/bin/env bash
# Full 2×2 factorial on a SINGLE GPU (5090) to eliminate cross-GPU confound.
# Phase 1: pinn_confirmatory (150 experiments) — A + D conditions
# Phase 2: pinn_shuffle_control (30 experiments) — B condition
#
# Estimated: ~12-15 hours total on RTX 5090 32GB
set -euo pipefail

cd ~/w/mems
export TORCHINDUCTOR_CUDAGRAPHS=0
export TORCHDYNAMO_DISABLE=1

PYTHON=~/w/env/bin/python
LOG_DIR=~/w/mems/logs
mkdir -p "$LOG_DIR"

echo "=== Phase 1: PINN Confirmatory (150 experiments) ==="
echo "Started: $(date)"

# Run all models sequentially to avoid GPU contention; parallel within each model
for MODEL in lstm tcn transformer; do
    echo "--- Model: $MODEL, started $(date) ---"
    $PYTHON scripts/run_pinn_confirmatory.py \
        --machine 5090 \
        --model "$MODEL" \
        --data-dir data \
        --output-dir runs/pinn_confirmatory \
        2>&1 | tee "$LOG_DIR/pinn_${MODEL}.log"
    echo "--- Model: $MODEL, finished $(date) ---"
done

echo "=== Phase 1 DONE: $(date) ==="
echo "=== Phase 2: Shuffle Control (30 experiments) ==="

for MODEL in lstm tcn transformer; do
    echo "--- Shuffle Control: $MODEL, started $(date) ---"
    $PYTHON scripts/run_pinn_confirmatory.py \
        --machine 5090 \
        --model "$MODEL" \
        --lambda 0 \
        --no-shuffle \
        --data-dir data \
        --output-dir runs/pinn_shuffle_control \
        2>&1 | tee "$LOG_DIR/shuffle_${MODEL}.log"
    echo "--- Shuffle Control: $MODEL, finished $(date) ---"
done

echo "=== ALL DONE: $(date) ==="
echo "Total experiments:"
find runs/pinn_confirmatory -name cv_report.json 2>/dev/null | wc -l
find runs/pinn_shuffle_control -name cv_report.json 2>/dev/null | wc -l
