#!/bin/bash
# Auto-sync 3090_extra LSTM TUM-VI results to 5090
# Purpose: when 3090_extra finishes before 5090 reaches LSTM TUM-VI,
#          rsync cv_report.json so 5090 auto-skips duplicates (0s skip)

ACE_DIR="/home/thc1006/dev/mems_ai_calibration_pytorch/runs/ace_matrix"
REMOTE="5090:~/dev/mems_ai_calibration_pytorch/runs/ace_matrix/"
PATTERN="ace_p1_*lstm_tumvi*"
INTERVAL=120  # check every 2 minutes
TARGET=25     # total LSTM TUM-VI experiments

echo "$(date): Auto-sync monitor started"
echo "  Watching: ${ACE_DIR}/${PATTERN}/cv_report.json"
echo "  Target: ${TARGET} cv_reports"
echo "  Interval: ${INTERVAL}s"
echo "  Remote: ${REMOTE}"
echo ""

while true; do
    # Count completed LSTM TUM-VI experiments locally
    DONE=$(find "${ACE_DIR}" -path "*lstm_tumvi*/cv_report.json" 2>/dev/null | wc -l)

    if [ "$DONE" -gt 0 ]; then
        echo "$(date): ${DONE}/${TARGET} completed, syncing to 5090..."
        # Sync only LSTM TUM-VI directories that have cv_report.json
        for dir in ${ACE_DIR}/${PATTERN}; do
            if [ -f "${dir}/cv_report.json" ]; then
                dirname=$(basename "$dir")
                rsync -az --include='cv_report.json' --include='train_config.json' \
                    --exclude='*' "${dir}/" "${REMOTE}${dirname}/" 2>/dev/null
            fi
        done
        echo "$(date): Synced ${DONE} results to 5090"
    else
        echo "$(date): ${DONE}/${TARGET} completed, waiting..."
    fi

    # Check if all done
    if [ "$DONE" -ge "$TARGET" ]; then
        echo "$(date): ALL ${TARGET} experiments complete! Final sync..."
        # Full sync of all LSTM TUM-VI dirs
        for dir in ${ACE_DIR}/${PATTERN}; do
            dirname=$(basename "$dir")
            rsync -az "${dir}/" "${REMOTE}${dirname}/" 2>/dev/null
        done
        echo "$(date): Final sync complete. Exiting."
        break
    fi

    # Also check if 3090_extra process is still alive
    if ! pgrep -f "3090_extra" > /dev/null 2>&1; then
        echo "$(date): WARNING - 3090_extra process died! Doing final sync of whatever exists..."
        for dir in ${ACE_DIR}/${PATTERN}; do
            if [ -f "${dir}/cv_report.json" ]; then
                dirname=$(basename "$dir")
                rsync -az "${dir}/" "${REMOTE}${dirname}/" 2>/dev/null
            fi
        done
        echo "$(date): Exiting due to dead process."
        break
    fi

    sleep "$INTERVAL"
done
