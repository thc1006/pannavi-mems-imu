#!/bin/bash
###############################################################################
# SLURM batch script for PINN Confirmatory Study on NCHC NANO5
#
# Cluster: NCHC NANO5 (H100 PCIe 80GB × 8 per node)
# Strategy: Request 1 node with 8 GPUs, run 8 parallel processes
#           Each process gets its own GPU via CUDA_VISIBLE_DEVICES
#           Experiments are seed-partitioned to avoid overlap
#
# Usage:
#   sbatch scripts/slurm_pinn_nano5.sh          # submit job
#   squeue --me                                  # check status
#   scancel <jobid>                              # cancel if needed
###############################################################################

#SBATCH --job-name=pinn-confirm
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=/work/hctsai1006/mems/logs/pinn_%j.out
#SBATCH --error=/work/hctsai1006/mems/logs/pinn_%j.err
#SBATCH --account=acd114172
#SBATCH --mail-type=END,FAIL

###############################################################################
# 0. Safety settings
###############################################################################
set -uo pipefail  # NOTE: not -e, because background jobs + wait need special handling

###############################################################################
# 1. Directories and paths (all on /work — persistent, not /tmp)
###############################################################################
WORK_ROOT="/work/hctsai1006/mems"
PROJECT="${WORK_ROOT}"
VENV="${WORK_ROOT}/env"
DATA_DIR="${WORK_ROOT}/data"
OUTPUT_DIR="${WORK_ROOT}/runs/pinn_confirmatory"
LOG_DIR="${WORK_ROOT}/logs"
SCRIPT="${WORK_ROOT}/scripts/run_pinn_confirmatory.py"

# Per-job log directory (preserves output even if SLURM output gets truncated)
JOB_LOG_DIR="${LOG_DIR}/job_${SLURM_JOB_ID}"
mkdir -p "${JOB_LOG_DIR}"

###############################################################################
# 2. Environment
###############################################################################
module purge
module load cuda/12.4

source "${VENV}/bin/activate"

export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Verify environment
echo "============================================================"
echo "PINN Confirmatory Study — NANO5 SLURM Job ${SLURM_JOB_ID}"
echo "============================================================"
echo "Date:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "Node:       ${SLURMD_NODENAME}"
echo "Python:     $(python3 --version 2>&1)"
echo "PyTorch:    $(python3 -c 'import torch; print(torch.__version__)' 2>&1)"
echo "CUDA avail: $(python3 -c 'import torch; print(torch.cuda.is_available())' 2>&1)"
echo "GPU count:  $(python3 -c 'import torch; print(torch.cuda.device_count())' 2>&1)"
echo "GPUs:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader 2>/dev/null
echo "Data dir:   ${DATA_DIR}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Job logs:   ${JOB_LOG_DIR}"
echo "============================================================"

# Verify GPU availability
GPU_COUNT=$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)
if [ "${GPU_COUNT}" -lt 8 ]; then
    echo "ERROR: Expected 8 GPUs, got ${GPU_COUNT}. Aborting."
    exit 1
fi

# Verify data files exist
MISSING=0
for seq in V1_02 V1_03 V2_01 V2_02 V2_03; do
    [ -f "${DATA_DIR}/euroc_${seq}.npz" ] || { echo "MISSING: euroc_${seq}.npz"; MISSING=1; }
done
for room in room1 room2 room3 room4 room5 room6; do
    [ -f "${DATA_DIR}/tumvi_${room}.npz" ] || { echo "MISSING: tumvi_${room}.npz"; MISSING=1; }
done
if [ "${MISSING}" -eq 1 ]; then
    echo "ERROR: Missing data files. Aborting."
    exit 1
fi
echo "Data check: all 11 npz files present."

# Verify script exists
if [ ! -f "${SCRIPT}" ]; then
    echo "ERROR: Script not found: ${SCRIPT}. Aborting."
    exit 1
fi

###############################################################################
# 3. Signal handling — graceful shutdown on SLURM timeout/cancel
###############################################################################
PIDS=()

cleanup() {
    echo ""
    echo "[$(date '+%H:%M:%S')] Received signal, stopping all workers..."
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null
        fi
    done
    # Give workers 30s to save state
    sleep 30
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -9 "$pid" 2>/dev/null
        fi
    done
    echo "[$(date '+%H:%M:%S')] Cleanup complete."
    # Count results
    FINAL_COUNT=$(find "${OUTPUT_DIR}" -name cv_report.json 2>/dev/null | wc -l)
    echo "Final result count: ${FINAL_COUNT}/150"
    exit 0
}
trap cleanup SIGTERM SIGINT SIGHUP

###############################################################################
# 4. Launch 8 GPU workers — seed-partitioned, no overlap
#
# Partition strategy (remaining 66 experiments, balanced ~8 exps/GPU):
#   GPU 0: tcn × euroc (5) → tcn × tumvi s31415 (4)          = 9 exps
#   GPU 1: tcn × tumvi seeds 42,123                           = 8 exps
#   GPU 2: tcn × tumvi seeds 314,2024                         = 8 exps
#   GPU 3: trans × euroc seeds 42 (3) → trans × tumvi s42 (4) = 7 exps
#   GPU 4: trans × euroc seeds 123 (4) → trans × tumvi s123 (4) = 8 exps
#   GPU 5: trans × euroc seeds 314,2024 (9)                   = 9 exps
#   GPU 6: trans × euroc seeds 31415 (5) → trans × tumvi s314 (4) = 9 exps
#   GPU 7: trans × tumvi seeds 2024,31415                     = 8 exps
#
# Total: 9+8+8+7+8+9+9+8 = 66  (balanced within ±1)
###############################################################################

RUN_CMD="python3 ${SCRIPT} --machine nano5 --data-dir ${DATA_DIR} --output-dir ${OUTPUT_DIR} --parallel-jobs 1"

# Helper: run with specific GPU
run_gpu() {
    local gpu_id=$1; shift
    CUDA_VISIBLE_DEVICES=${gpu_id} ${RUN_CMD} "$@"
}

echo ""
echo "[$(date '+%H:%M:%S')] Launching 8 GPU workers..."
echo ""

# GPU 0: tcn × euroc → tcn × tumvi s31415
(
    run_gpu 0 --model tcn --dataset euroc
    run_gpu 0 --model tcn --dataset tumvi --seeds "31415"
) >> "${JOB_LOG_DIR}/gpu0.log" 2>&1 &
PIDS+=($!)
echo "  GPU 0: tcn×euroc → tcn×tumvi s31415 (PID $!)"

# GPU 1: tcn × tumvi s42,123
(
    run_gpu 1 --model tcn --dataset tumvi --seeds "42,123"
) >> "${JOB_LOG_DIR}/gpu1.log" 2>&1 &
PIDS+=($!)
echo "  GPU 1: tcn×tumvi s42,123 (PID $!)"

# GPU 2: tcn × tumvi s314,2024
(
    run_gpu 2 --model tcn --dataset tumvi --seeds "314,2024"
) >> "${JOB_LOG_DIR}/gpu2.log" 2>&1 &
PIDS+=($!)
echo "  GPU 2: tcn×tumvi s314,2024 (PID $!)"

# GPU 3: trans × euroc s42 → trans × tumvi s42
(
    run_gpu 3 --model transformer --dataset euroc --seeds "42"
    run_gpu 3 --model transformer --dataset tumvi --seeds "42"
) >> "${JOB_LOG_DIR}/gpu3.log" 2>&1 &
PIDS+=($!)
echo "  GPU 3: trans×euroc s42 → trans×tumvi s42 (PID $!)"

# GPU 4: trans × euroc s123 → trans × tumvi s123
(
    run_gpu 4 --model transformer --dataset euroc --seeds "123"
    run_gpu 4 --model transformer --dataset tumvi --seeds "123"
) >> "${JOB_LOG_DIR}/gpu4.log" 2>&1 &
PIDS+=($!)
echo "  GPU 4: trans×euroc s123 → trans×tumvi s123 (PID $!)"

# GPU 5: trans × euroc s314,2024
(
    run_gpu 5 --model transformer --dataset euroc --seeds "314,2024"
) >> "${JOB_LOG_DIR}/gpu5.log" 2>&1 &
PIDS+=($!)
echo "  GPU 5: trans×euroc s314,2024 (PID $!)"

# GPU 6: trans × euroc s31415 → trans × tumvi s314
(
    run_gpu 6 --model transformer --dataset euroc --seeds "31415"
    run_gpu 6 --model transformer --dataset tumvi --seeds "314"
) >> "${JOB_LOG_DIR}/gpu6.log" 2>&1 &
PIDS+=($!)
echo "  GPU 6: trans×euroc s31415 → trans×tumvi s314 (PID $!)"

# GPU 7: trans × tumvi s2024,31415
(
    run_gpu 7 --model transformer --dataset tumvi --seeds "2024,31415"
) >> "${JOB_LOG_DIR}/gpu7.log" 2>&1 &
PIDS+=($!)
echo "  GPU 7: trans×tumvi s2024,31415 (PID $!)"

echo ""
echo "[$(date '+%H:%M:%S')] All 8 workers launched. Waiting..."
echo "Worker PIDs: ${PIDS[*]}"
echo ""

###############################################################################
# 5. Wait for all workers, track progress
###############################################################################
FAIL_COUNT=0
DONE_COUNT=0

for pid in "${PIDS[@]}"; do
    wait "$pid"
    EXIT_CODE=$?
    DONE_COUNT=$((DONE_COUNT + 1))
    if [ "${EXIT_CODE}" -ne 0 ]; then
        FAIL_COUNT=$((FAIL_COUNT + 1))
        echo "[$(date '+%H:%M:%S')] Worker PID ${pid} FAILED (exit=${EXIT_CODE}) [${DONE_COUNT}/8]"
    else
        echo "[$(date '+%H:%M:%S')] Worker PID ${pid} completed OK [${DONE_COUNT}/8]"
    fi
done

###############################################################################
# 6. Final report
###############################################################################
echo ""
echo "============================================================"
echo "PINN Confirmatory Study — FINAL REPORT"
echo "============================================================"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       ${SLURMD_NODENAME}"
echo "Completed:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "Workers:    $((8 - FAIL_COUNT))/8 succeeded, ${FAIL_COUNT} failed"
echo ""

# Count results
TOTAL=$(find "${OUTPUT_DIR}" -name cv_report.json 2>/dev/null | wc -l)
echo "Total cv_report.json: ${TOTAL}/150"
echo ""

# Breakdown by model×dataset
for model in lstm tcn transformer; do
    for ds in euroc tumvi; do
        COUNT=$(find "${OUTPUT_DIR}" -name cv_report.json -path "*/${model}_${ds}_*" 2>/dev/null | wc -l)
        echo "  ${model} × ${ds}: ${COUNT}/25"
    done
done

echo ""
echo "Results in: ${OUTPUT_DIR}"
echo "Logs in:    ${JOB_LOG_DIR}"
echo "============================================================"

# Save summary JSON for easy parsing
python3 -c "
import json, os
from pathlib import Path

output_dir = Path('${OUTPUT_DIR}')
results = {}
for cv in sorted(output_dir.glob('*/cv_report.json')):
    exp_id = cv.parent.name
    try:
        data = json.loads(cv.read_text())
        results[exp_id] = {
            'global_imp': data.get('global_improvement_pct'),
            'mean_err': data.get('mean_final_error_deg'),
        }
    except Exception:
        results[exp_id] = {'error': 'parse_failed'}

summary = {
    'job_id': '${SLURM_JOB_ID}',
    'total': len(results),
    'target': 150,
    'results': results,
}
out_path = Path('${JOB_LOG_DIR}') / 'summary.json'
out_path.write_text(json.dumps(summary, indent=2))
print(f'Summary saved to {out_path}')
" 2>&1

exit ${FAIL_COUNT}
