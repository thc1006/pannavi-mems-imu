#!/bin/bash
# auto_pull_and_migrate.sh
# 1) Auto-pull: every 60s scan all machines, pull completed cv_report.json to 3090
# 2) Migration: once s8/s11 finish, reassign Spark's experiments to them
#
# Usage: nohup bash scripts/auto_pull_and_migrate.sh >> ~/auto_pull_migrate.log 2>&1 &

set -u
LOCAL_DIR=~/dev/mems_ai_calibration_pytorch/runs/transformer_benchmark
LOG=~/auto_pull_migrate.log
TOTAL=20

# ===== Machine → Experiment mapping =====
# Remote machines (not 3090 which is local)
declare -A REMOTE_PATHS
REMOTE_PATHS[5090]="~/dev/mems_ai_calibration_pytorch/runs/transformer_benchmark"
REMOTE_PATHS[dgx-spark]="~/dev/thc1006/mems_ai_calibration_pytorch/runs/transformer_benchmark"
REMOTE_PATHS[s8]="~/w/runs/transformer_benchmark"
REMOTE_PATHS[s9]="~/w/runs/transformer_benchmark"
REMOTE_PATHS[s11]="~/w/runs/transformer_benchmark"
REMOTE_PATHS[s20]="~/w/runs/transformer_benchmark"
REMOTE_PATHS[s21]="~/w/runs/transformer_benchmark"
REMOTE_PATHS[s22]="~/w/runs/transformer_benchmark"

# What each machine is responsible for
declare -A MACHINE_EXPS
MACHINE_EXPS[5090]="transformer_euroc_mse_ood_s123 transformer_euroc_mse_ood_s314 transformer_euroc_mse_ood_s2024 transformer_euroc_mse_ood_s31415"
MACHINE_EXPS[dgx-spark]="transformer_tumvi_mse_ood_s314 transformer_tumvi_mse_ood_s2024"
MACHINE_EXPS[s8]="transformer_tumvi_mse_ood_s123"
MACHINE_EXPS[s9]="transformer_tumvi_mse_noood_s2024"
MACHINE_EXPS[s11]="transformer_tumvi_mse_ood_s42"
MACHINE_EXPS[s20]="transformer_tumvi_mse_noood_s314"
MACHINE_EXPS[s21]="transformer_tumvi_mse_ood_s31415"
MACHINE_EXPS[s22]="transformer_tumvi_mse_noood_s31415"

# 3090 local experiments
LOCAL_EXPS="transformer_tumvi_mse_noood_s42 transformer_tumvi_mse_noood_s123"

# Migration state
MIGRATED_S11=false
MIGRATED_S8=false
SPARK_KILLED=false

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG"
}

# Check if a local cv_report.json is a real result (not placeholder)
is_real_local() {
    local f="$1"
    [ -f "$f" ] && python3 -c "import json; d=json.load(open('$f')); exit(0 if 'folds' in d or 'fold_results' in d else 1)" 2>/dev/null
}

# Check if remote has real result
is_real_remote() {
    local host="$1" remote_path="$2"
    local result
    result=$(ssh -o ConnectTimeout=5 -o BatchMode=yes "$host" \
        "python3 -c \"import json; d=json.load(open('$remote_path')); print('REAL' if 'folds' in d or 'fold_results' in d else 'PH')\"" 2>/dev/null)
    [ "$result" = "REAL" ]
}

# Check if transformer benchmark is still running on a remote machine
is_running() {
    local host="$1"
    local count
    # Use pgrep -cf (count mode) to avoid matching the SSH wrapper shell
    count=$(ssh -o ConnectTimeout=5 -o BatchMode=yes "$host" \
        "pgrep -cf 'python.*transformer'" 2>/dev/null)
    [ "${count:-0}" -gt 0 ]
}

# Count locally completed experiments
count_done() {
    local count=0
    for d in "$LOCAL_DIR"/transformer_*/cv_report.json; do
        [ -f "$d" ] && is_real_local "$d" && count=$((count + 1))
    done
    echo "$count"
}

# ===== PULL FUNCTION =====
pull_results() {
    # Pull from remote machines
    for host in "${!REMOTE_PATHS[@]}"; do
        local remote_base="${REMOTE_PATHS[$host]}"
        local exps="${MACHINE_EXPS[$host]}"

        for exp in $exps; do
            local local_report="$LOCAL_DIR/$exp/cv_report.json"

            # Skip if already have real result locally
            if is_real_local "$local_report"; then
                continue
            fi

            # Check remote
            if is_real_remote "$host" "$remote_base/$exp/cv_report.json"; then
                log "PULLING $exp from $host"
                mkdir -p "$LOCAL_DIR/$exp"
                if scp -o ConnectTimeout=10 -o BatchMode=yes \
                    "$host:$remote_base/$exp/cv_report.json" \
                    "$local_report" 2>/dev/null; then
                    log "  SUCCESS: $exp from $host"
                else
                    log "  FAILED: $exp from $host"
                fi
            fi
        done
    done

    # Check 3090 local experiments (no pull needed, just verify)
    for exp in $LOCAL_EXPS; do
        local local_report="$LOCAL_DIR/$exp/cv_report.json"
        if is_real_local "$local_report"; then
            : # Already done
        fi
    done
}

# ===== MIGRATION FUNCTION =====
try_migrate() {
    # Migration: s11 → tumvi_ood_s314 (from Spark)
    if [ "$MIGRATED_S11" = false ] && ! is_running s11; then
        # s11 finished its original experiment (tumvi_ood_s42)
        # First pull its result
        local s11_result="$LOCAL_DIR/transformer_tumvi_mse_ood_s42/cv_report.json"
        if ! is_real_local "$s11_result"; then
            log "MIGRATE: Pulling s11's completed tumvi_ood_s42"
            mkdir -p "$LOCAL_DIR/transformer_tumvi_mse_ood_s42"
            scp -o ConnectTimeout=10 s11:~/w/runs/transformer_benchmark/transformer_tumvi_mse_ood_s42/cv_report.json \
                "$s11_result" 2>/dev/null
        fi

        # Check if tumvi_ood_s314 is already done (maybe Spark finished it)
        if is_real_local "$LOCAL_DIR/transformer_tumvi_mse_ood_s314/cv_report.json"; then
            log "MIGRATE: tumvi_ood_s314 already completed, skipping s11 migration"
            MIGRATED_S11=true
        else
            log "MIGRATE: Assigning tumvi_ood_s314 to s11"
            # Remove placeholder so script will pick it up
            ssh s11 "rm -f ~/w/runs/transformer_benchmark/transformer_tumvi_mse_ood_s314/cv_report.json" 2>/dev/null
            # Launch
            ssh s11 "cd ~/w && nohup bash -c 'export PATH=~/w/mf/envs/t/bin:\$PATH && TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_CUDAGRAPHS=0 python scripts/run_transformer_benchmark.py --machine s11 --parallel-jobs 1 --data-dir data --output-dir runs/transformer_benchmark' >> nohup_run2.out 2>&1 &" 2>/dev/null
            log "MIGRATE: s11 relaunched for tumvi_ood_s314"
            MIGRATED_S11=true
            # Update tracking
            MACHINE_EXPS[s11]="${MACHINE_EXPS[s11]} transformer_tumvi_mse_ood_s314"
        fi
    fi

    # Migration: s8 → tumvi_ood_s2024 (from Spark)
    if [ "$MIGRATED_S8" = false ] && ! is_running s8; then
        # s8 finished its original experiment (tumvi_ood_s123)
        local s8_result="$LOCAL_DIR/transformer_tumvi_mse_ood_s123/cv_report.json"
        if ! is_real_local "$s8_result"; then
            log "MIGRATE: Pulling s8's completed tumvi_ood_s123"
            mkdir -p "$LOCAL_DIR/transformer_tumvi_mse_ood_s123"
            scp -o ConnectTimeout=10 s8:~/w/runs/transformer_benchmark/transformer_tumvi_mse_ood_s123/cv_report.json \
                "$s8_result" 2>/dev/null
        fi

        # Check if tumvi_ood_s2024 is already done
        if is_real_local "$LOCAL_DIR/transformer_tumvi_mse_ood_s2024/cv_report.json"; then
            log "MIGRATE: tumvi_ood_s2024 already completed, skipping s8 migration"
            MIGRATED_S8=true
        else
            log "MIGRATE: Assigning tumvi_ood_s2024 to s8"
            ssh s8 "rm -f ~/w/runs/transformer_benchmark/transformer_tumvi_mse_ood_s2024/cv_report.json" 2>/dev/null
            ssh s8 "cd ~/w && nohup bash -c 'export PATH=~/w/mc/envs/t/bin:\$PATH && TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_CUDAGRAPHS=0 python scripts/run_transformer_benchmark.py --machine s8 --parallel-jobs 1 --data-dir data --output-dir runs/transformer_benchmark' >> nohup_run2.out 2>&1 &" 2>/dev/null
            log "MIGRATE: s8 relaunched for tumvi_ood_s2024"
            MIGRATED_S8=true
            MACHINE_EXPS[s8]="${MACHINE_EXPS[s8]} transformer_tumvi_mse_ood_s2024"
        fi
    fi

    # Once both migrated, kill Spark
    if [ "$MIGRATED_S11" = true ] && [ "$MIGRATED_S8" = true ] && [ "$SPARK_KILLED" = false ]; then
        log "MIGRATE: Both experiments reassigned. Killing Spark..."
        ssh dgx-spark "pkill -f run_transformer_benchmark" 2>/dev/null
        SPARK_KILLED=true
        log "MIGRATE: Spark killed. Migration complete!"
        # Remove Spark from tracking (its experiments are now on s8/s11)
        unset MACHINE_EXPS[dgx-spark]
    fi
}

# ===== MAIN LOOP =====
log "=========================================="
log "Auto-pull + Migration monitor STARTED"
log "Total experiments: $TOTAL"
log "=========================================="

while true; do
    # Pull completed results
    pull_results

    # Try migration if not done yet
    if [ "$SPARK_KILLED" = false ]; then
        try_migrate
    fi

    # Report progress
    done=$(count_done)
    log "Progress: $done/$TOTAL completed locally"

    if [ "$done" -ge "$TOTAL" ]; then
        log "=========================================="
        log "ALL $TOTAL EXPERIMENTS COMPLETE!"
        log "=========================================="
        break
    fi

    sleep 60
done
