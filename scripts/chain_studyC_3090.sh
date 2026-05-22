#!/bin/bash
set -e
cd ~/dev/mems_ai_calibration_pytorch

echo "[$(date)] Waiting for Study B to finish..."
while pgrep -f 'studyB_pinn_lambda' > /dev/null 2>&1; do
    sleep 30
done
echo "[$(date)] Study B done. Starting Study C (seed123)..."

TORCHINDUCTOR_CUDAGRAPHS=0 .venv/bin/python scripts/run_rigorous_followup_studies.py \
  --preset C --study label_noise \
  --output runs/studyC_c8_3090 \
  --seeds 123 \
  --datasets euroc tumvi --losses huber \
  --parallel-runs 4 --dataloader-workers 4 \
  --max-retries 2 --retry-backoff-sec 5

echo "[$(date)] seed123 done. Starting seed2027..."

TORCHINDUCTOR_CUDAGRAPHS=0 .venv/bin/python scripts/run_rigorous_followup_studies.py \
  --preset C --study label_noise \
  --output runs/studyC_c8_3090 \
  --seeds 2027 \
  --datasets euroc tumvi --losses huber \
  --parallel-runs 4 --dataloader-workers 4 \
  --max-retries 2 --retry-backoff-sec 5

echo "[$(date)] Study C seed123+seed2027 complete."
