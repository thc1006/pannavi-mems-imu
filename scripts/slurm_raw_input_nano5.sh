#!/bin/bash
###############################################################################
# SLURM batch script for Raw-Input Ablation on NCHC NANO5
#
# 20 experiments: 4 models × 5 seeds × EuRoC only
# Strategy: 4 GPUs, one per model (5 sequential runs each)
# Expected wall time: ~2-3 hours
###############################################################################

#SBATCH --job-name=raw-input
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/work/hctsai1006/mems/logs/raw_input_%j.out
#SBATCH --error=/work/hctsai1006/mems/logs/raw_input_%j.err
#SBATCH --account=acd114172
#SBATCH --mail-type=END,FAIL

###############################################################################
# 0. Safety settings
###############################################################################
set -uo pipefail

###############################################################################
# 1. Directories and paths
###############################################################################
WORK_ROOT="/work/hctsai1006/mems"
VENV="${WORK_ROOT}/env"
DATA_DIR="${WORK_ROOT}/data"
OUTPUT_DIR="${WORK_ROOT}/runs/raw_input_ablation_nano5"
LOG_DIR="${WORK_ROOT}/logs"
SCRIPT="${WORK_ROOT}/scripts/run_raw_input_ablation.py"

JOB_LOG_DIR="${LOG_DIR}/job_${SLURM_JOB_ID}"
mkdir -p "${JOB_LOG_DIR}" "${OUTPUT_DIR}"

###############################################################################
# 2. Environment
###############################################################################
module purge
module load cuda/12.4

source "${VENV}/bin/activate"

export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "============================================================"
echo "Raw-Input Ablation — NANO5 SLURM Job ${SLURM_JOB_ID}"
echo "============================================================"
echo "Date:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "Node:       ${SLURMD_NODENAME}"
echo "Python:     $(python3 --version 2>&1)"
echo "PyTorch:    $(python3 -c 'import torch; print(torch.__version__)' 2>&1)"
echo "GPU count:  $(python3 -c 'import torch; print(torch.cuda.device_count())' 2>&1)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null
echo "Output dir: ${OUTPUT_DIR}"
echo "============================================================"

# Verify GPUs
GPU_COUNT=$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)
if [ "${GPU_COUNT}" -lt 4 ]; then
    echo "ERROR: Expected 4 GPUs, got ${GPU_COUNT}. Aborting."
    exit 1
fi

# Verify data
MISSING=0
for seq in V1_02 V1_03 V2_01 V2_02 V2_03; do
    [ -f "${DATA_DIR}/euroc_${seq}.npz" ] || { echo "MISSING: euroc_${seq}.npz"; MISSING=1; }
done
if [ "${MISSING}" -eq 1 ]; then
    echo "ERROR: Missing data files. Aborting."
    exit 1
fi
echo "Data check: all 5 EuRoC npz files present."

# Verify script
if [ ! -f "${SCRIPT}" ]; then
    echo "ERROR: Script not found: ${SCRIPT}. Aborting."
    exit 1
fi

# Verify batch_size=4096 in script (critical fix)
if ! grep -q '"batch_size": 4096' "${SCRIPT}"; then
    echo "ERROR: batch_size not 4096 in script! Aborting."
    exit 1
fi
echo "batch_size check: 4096 confirmed."

###############################################################################
# 3. Signal handling
###############################################################################
PIDS=()

cleanup() {
    echo ""
    echo "[$(date '+%H:%M:%S')] Received signal, stopping all workers..."
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && kill -TERM "$pid" 2>/dev/null
    done
    sleep 30
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
    done
    echo "[$(date '+%H:%M:%S')] Cleanup complete."
    FINAL_COUNT=$(find "${OUTPUT_DIR}" -name cv_report.json 2>/dev/null | wc -l)
    echo "Final result count: ${FINAL_COUNT}/20"
    exit 0
}
trap cleanup SIGTERM SIGINT SIGHUP

###############################################################################
# 4. Launch 4 GPU workers — one model per GPU, 5 seeds each
###############################################################################
RUN_CMD="python3 ${SCRIPT} --data-dir ${DATA_DIR} --outdir ${OUTPUT_DIR}"

echo ""
echo "[$(date '+%H:%M:%S')] Launching 4 GPU workers (one per model)..."
echo ""

# GPU 0: MLP × 5 seeds
CUDA_VISIBLE_DEVICES=0 ${RUN_CMD} --models mlp \
    >> "${JOB_LOG_DIR}/gpu0_mlp.log" 2>&1 &
PIDS+=($!)
echo "  GPU 0: MLP × 5 seeds (PID $!)"

# GPU 1: LSTM × 5 seeds
CUDA_VISIBLE_DEVICES=1 ${RUN_CMD} --models lstm \
    >> "${JOB_LOG_DIR}/gpu1_lstm.log" 2>&1 &
PIDS+=($!)
echo "  GPU 1: LSTM × 5 seeds (PID $!)"

# GPU 2: TCN × 5 seeds
CUDA_VISIBLE_DEVICES=2 ${RUN_CMD} --models tcn \
    >> "${JOB_LOG_DIR}/gpu2_tcn.log" 2>&1 &
PIDS+=($!)
echo "  GPU 2: TCN × 5 seeds (PID $!)"

# GPU 3: Transformer × 5 seeds
CUDA_VISIBLE_DEVICES=3 ${RUN_CMD} --models transformer \
    >> "${JOB_LOG_DIR}/gpu3_transformer.log" 2>&1 &
PIDS+=($!)
echo "  GPU 3: Transformer × 5 seeds (PID $!)"

echo ""
echo "[$(date '+%H:%M:%S')] All 4 workers launched. Waiting..."
echo "Worker PIDs: ${PIDS[*]}"
echo ""

###############################################################################
# 5. Wait for all workers
###############################################################################
FAIL_COUNT=0
DONE_COUNT=0

for pid in "${PIDS[@]}"; do
    wait "$pid"
    EXIT_CODE=$?
    DONE_COUNT=$((DONE_COUNT + 1))
    if [ "${EXIT_CODE}" -ne 0 ]; then
        FAIL_COUNT=$((FAIL_COUNT + 1))
        echo "[$(date '+%H:%M:%S')] Worker PID ${pid} FAILED (exit=${EXIT_CODE}) [${DONE_COUNT}/4]"
    else
        echo "[$(date '+%H:%M:%S')] Worker PID ${pid} completed OK [${DONE_COUNT}/4]"
    fi
done

###############################################################################
# 6. Final report
###############################################################################
echo ""
echo "============================================================"
echo "Raw-Input Ablation — FINAL REPORT"
echo "============================================================"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       ${SLURMD_NODENAME}"
echo "Completed:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "Workers:    $((4 - FAIL_COUNT))/4 succeeded, ${FAIL_COUNT} failed"
echo ""

TOTAL=$(find "${OUTPUT_DIR}" -name cv_report.json 2>/dev/null | wc -l)
echo "Total cv_report.json: ${TOTAL}/20"
echo ""

for model in mlp lstm tcn transformer; do
    COUNT=$(find "${OUTPUT_DIR}" -name cv_report.json -path "*/${model}_*" 2>/dev/null | wc -l)
    echo "  ${model}: ${COUNT}/5"
done

echo ""
echo "Results in: ${OUTPUT_DIR}"
echo "Logs in:    ${JOB_LOG_DIR}"
echo "============================================================"

# Save summary JSON
python3 -c "
import json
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
            'batch_size': 4096,
        }
    except Exception:
        results[exp_id] = {'error': 'parse_failed'}

summary = {
    'job_id': '${SLURM_JOB_ID}',
    'total': len(results),
    'target': 20,
    'ablation': 'raw_input_7dim',
    'batch_size': 4096,
    'results': results,
}
out_path = Path('${JOB_LOG_DIR}') / 'summary.json'
out_path.write_text(json.dumps(summary, indent=2))
print(f'Summary saved to {out_path}')
" 2>&1

exit ${FAIL_COUNT}
