#!/bin/bash
# Huber Delta Sweep Extension — add seeds 31415 and 424242
# Usage: bash scripts/sweep_huber_delta_ext.sh <dataset> <model> [gpu_id] [python_cmd]
set -euo pipefail

DATASET=${1:?Usage: sweep_huber_delta_ext.sh <dataset> <model> [gpu_id] [python_cmd]}
MODEL=${2:?Usage: sweep_huber_delta_ext.sh <dataset> <model> [gpu_id] [python_cmd]}
GPU=${3:-0}
PYTHON_CMD=${4:-"uv run python"}

SEEDS=(31415 424242)
DELTAS=(0.0003 0.003 0.01 0.05)

# Select base config
if [ "$DATASET" = "euroc" ]; then
  case "$MODEL" in
    lstm) BASE_CONFIG="configs/euroc_lstm_rtx3090_maxperf.yaml" ;;
    tcn)  BASE_CONFIG="configs/euroc_tcn.yaml" ;;
    mlp)  BASE_CONFIG="configs/euroc_mlp.yaml" ;;
    *)    echo "Unknown model: $MODEL"; exit 1 ;;
  esac
  CV_SCRIPT="scripts/cross_validate_euroc.py"
else
  case "$MODEL" in
    lstm) BASE_CONFIG="configs/tumvi_lstm_gtsam_huber.yaml" ;;
    tcn)  BASE_CONFIG="configs/tumvi_tcn_gtsam.yaml" ;;
    mlp)  BASE_CONFIG="configs/tumvi_mlp_gtsam.yaml" ;;
    *)    echo "Unknown model: $MODEL"; exit 1 ;;
  esac
  CV_SCRIPT="scripts/cross_validate_tumvi.py"
fi

echo "[$(date)] Huber Delta Sweep EXT: dataset=$DATASET model=$MODEL gpu=$GPU"
echo "[$(date)] Base config: $BASE_CONFIG"
echo "[$(date)] Deltas: ${DELTAS[*]}"
echo "[$(date)] Seeds: ${SEEDS[*]}"

COMPLETED=0
SKIPPED=0
FAILED=0
TOTAL=$(( ${#DELTAS[@]} * ${#SEEDS[@]} ))

for delta in "${DELTAS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    OUTDIR="runs/huber_delta_sweep/${DATASET}_${MODEL}_delta${delta}_seed${seed}"
    IDX=$(( COMPLETED + SKIPPED + FAILED + 1 ))
    if [ -f "${OUTDIR}/cv_report.json" ]; then
      echo "SKIP ${OUTDIR} (existing report)"
      SKIPPED=$((SKIPPED + 1))
      continue
    fi

    # Create temporary config with overridden huber_delta
    TMP_CONFIG="/tmp/huber_delta_${DATASET}_${MODEL}_d${delta}_s${seed}.yaml"
    cp "$BASE_CONFIG" "$TMP_CONFIG"

    $PYTHON_CMD -c "
import yaml
with open('$TMP_CONFIG') as f:
    cfg = yaml.safe_load(f)
cfg.setdefault('train', {})
cfg['train']['loss_fn'] = 'huber'
cfg['train']['huber_delta'] = $delta
cfg['train']['temporal_split'] = True
cfg['seed'] = $seed
with open('$TMP_CONFIG', 'w') as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
"

    echo "[$(date)] [${IDX}/${TOTAL}] delta=$delta seed=$seed → $OUTDIR"
    if CUDA_VISIBLE_DEVICES=$GPU \
      TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_CUDAGRAPHS=0 \
      $PYTHON_CMD "$CV_SCRIPT" \
        --config "$TMP_CONFIG" \
        --outdir "$OUTDIR" \
        --data-dir data 2>&1 | tail -3; then
      COMPLETED=$((COMPLETED + 1))
      echo "OK ${OUTDIR}"
    else
      FAILED=$((FAILED + 1))
      echo "FAIL ${OUTDIR}"
    fi

    rm -f "$TMP_CONFIG"
  done
done

echo "[$(date)] Sweep EXT complete: dataset=$DATASET model=$MODEL"
echo "[$(date)] Completed=$COMPLETED Skipped=$SKIPPED Failed=$FAILED"
