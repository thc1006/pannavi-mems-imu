#!/bin/bash
# simple_auto_pull.sh — Robust auto-pull for transformer benchmark results
# Only uses scp (no remote SSH execution), so it won't hang.
# Usage: nohup bash scripts/simple_auto_pull.sh &

LOCAL_DIR=~/dev/mems_ai_calibration_pytorch/runs/transformer_benchmark
LOG=~/auto_pull.log
TOTAL=20

is_real() {
    python3 -c "import json; d=json.load(open('$1')); exit(0 if 'folds' in d or 'fold_results' in d else 1)" 2>/dev/null
}

count_done() {
    local c=0
    for f in "$LOCAL_DIR"/transformer_*/cv_report.json; do
        [ -f "$f" ] && is_real "$f" && c=$((c+1))
    done
    echo $c
}

# Machine configs: "ssh_host remote_base experiment1 experiment2 ..."
CONFIGS=(
    "5090 ~/dev/mems_ai_calibration_pytorch/runs/transformer_benchmark transformer_euroc_mse_ood_s123 transformer_euroc_mse_ood_s314 transformer_euroc_mse_ood_s2024 transformer_euroc_mse_ood_s31415"
    "s8 ~/w/runs/transformer_benchmark transformer_tumvi_mse_ood_s123 transformer_tumvi_mse_ood_s2024"
    "s9 ~/w/runs/transformer_benchmark transformer_tumvi_mse_noood_s2024"
    "s11 ~/w/runs/transformer_benchmark transformer_tumvi_mse_ood_s42 transformer_tumvi_mse_ood_s314"
    "s20 ~/w/runs/transformer_benchmark transformer_tumvi_mse_noood_s314"
    "s21 ~/w/runs/transformer_benchmark transformer_tumvi_mse_ood_s31415 transformer_euroc_mse_ood_s31415"
    "s22 ~/w/runs/transformer_benchmark transformer_tumvi_mse_noood_s31415"
)
# Note: 3090 local experiments (tumvi_noood_s42, tumvi_noood_s123) don't need pulling

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Auto-pull started. Target: $TOTAL experiments." >> "$LOG"

while true; do
    done=$(count_done)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Progress: $done/$TOTAL" >> "$LOG"

    if [ "$done" -ge "$TOTAL" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL $TOTAL EXPERIMENTS COMPLETE!" >> "$LOG"
        break
    fi

    for config in "${CONFIGS[@]}"; do
        read -r host remote_base rest <<< "$config"
        for exp in $rest; do
            local_f="$LOCAL_DIR/$exp/cv_report.json"

            # Skip if already real locally
            [ -f "$local_f" ] && is_real "$local_f" && continue

            # Try scp (will fail silently if not ready)
            mkdir -p "$LOCAL_DIR/$exp"
            tmp=$(mktemp)
            if scp -o ConnectTimeout=5 -o BatchMode=yes \
                "$host:$remote_base/$exp/cv_report.json" "$tmp" 2>/dev/null; then
                if is_real "$tmp"; then
                    mv "$tmp" "$local_f"
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')] PULLED: $exp from $host" >> "$LOG"
                else
                    rm -f "$tmp"
                fi
            else
                rm -f "$tmp"
            fi
        done
    done

    sleep 60
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Auto-pull finished." >> "$LOG"
