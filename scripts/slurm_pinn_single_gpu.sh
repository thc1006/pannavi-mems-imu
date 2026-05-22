#!/bin/bash
###############################################################################
# SLURM batch script — PINN Confirmatory Study (SINGLE GPU design)
#
# CRITICAL: All 180 experiments (150 confirmatory + 30 shuffle control)
#           MUST run on the SAME GPU to avoid cross-GPU confound.
#
# Cluster: NCHC NANO5 (H100 PCIe 80GB)
# Strategy: 1 GPU, 4 parallel Python workers sharing it
#
# Usage:
#   cd /work/hctsai1006/mems && sbatch scripts/slurm_pinn_single_gpu.sh
###############################################################################

#SBATCH --job-name=pinn-single-gpu
#SBATCH --partition=normal
#SBATCH --account=acd114172
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/work/hctsai1006/mems/logs/pinn_single_%j.out
#SBATCH --error=/work/hctsai1006/mems/logs/pinn_single_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --signal=B:SIGTERM@300

###############################################################################
# 0. Safety settings — NO set -e (let Python handle errors internally)
###############################################################################
set -uo pipefail

###############################################################################
# 1. Directories
###############################################################################
WORK="/work/hctsai1006/mems"
VENV="${WORK}/env"
DATA="${WORK}/data"
CONFIRM="${WORK}/runs/pinn_confirmatory"
SHUFFLE="${WORK}/runs/pinn_shuffle_control"
LOGDIR="${WORK}/logs"
SCRIPT="${WORK}/scripts/run_pinn_confirmatory.py"

mkdir -p "${LOGDIR}" "${CONFIRM}" "${SHUFFLE}"

###############################################################################
# 2. Environment
###############################################################################
module purge
module load cuda/12.4

# Fix venv symlink: compute nodes have python3=/usr/bin/python3 (3.6),
# but python3.11 is at /usr/bin/python3.11. Re-link before activate.
ln -sf /usr/bin/python3.11 "${VENV}/bin/python3"
ln -sf /usr/bin/python3.11 "${VENV}/bin/python"

source "${VENV}/bin/activate"

export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

###############################################################################
# 2b. Copy data to /dev/shm (RAM disk) for zero-latency I/O
###############################################################################
SHM_DATA="/dev/shm/pinn_data_${SLURM_JOB_ID}"
mkdir -p "${SHM_DATA}"
cp "${DATA}"/*.npz "${SHM_DATA}/"
echo "Data copied to RAM disk: ${SHM_DATA} ($(du -sh ${SHM_DATA} | cut -f1))"
# Override DATA to point to RAM disk
DATA="${SHM_DATA}"

# RAM disk cleanup is handled in the main cleanup() and at script end

###############################################################################
# 3. Verify environment
###############################################################################
echo "============================================================"
echo "PINN Confirmatory Study — SINGLE GPU Design"
echo "Job: ${SLURM_JOB_ID}  Node: ${SLURMD_NODENAME:-unknown}"
echo "Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo "Python:     $(python3 --version 2>&1)"
echo "PyTorch:    $(python3 -c 'import torch; print(torch.__version__)' 2>&1)"
echo "CUDA avail: $(python3 -c 'import torch; print(torch.cuda.is_available())' 2>&1)"
echo "GPU count:  $(python3 -c 'import torch; print(torch.cuda.device_count())' 2>&1)"
echo "GPU info:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader 2>/dev/null
echo ""

# Verify EXACTLY 1 GPU visible (critical for single-GPU design)
GPU_COUNT=$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)
if [ "${GPU_COUNT}" -ne 1 ]; then
    echo "WARNING: Expected 1 GPU, got ${GPU_COUNT}."
    echo "Forcing CUDA_VISIBLE_DEVICES=0 to ensure single-GPU."
    export CUDA_VISIBLE_DEVICES=0
    GPU_COUNT=$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)
    echo "After override: ${GPU_COUNT} GPU(s)"
fi

# Verify all 11 data files
MISSING=0
for seq in V1_02 V1_03 V2_01 V2_02 V2_03; do
    [ -f "${DATA}/euroc_${seq}.npz" ] || { echo "MISSING: euroc_${seq}.npz"; MISSING=1; }
done
for room in room1 room2 room3 room4 room5 room6; do
    [ -f "${DATA}/tumvi_${room}.npz" ] || { echo "MISSING: tumvi_${room}.npz"; MISSING=1; }
done
if [ "${MISSING}" -eq 1 ]; then
    echo "ERROR: Missing data files. Aborting."
    exit 1
fi
echo "Data check: all 11 npz files present."

# Verify script
if [ ! -f "${SCRIPT}" ]; then
    echo "ERROR: Script not found: ${SCRIPT}"
    exit 1
fi
echo "Script:     ${SCRIPT}"
echo "Confirm:    ${CONFIRM}"
echo "Shuffle:    ${SHUFFLE}"
echo "============================================================"

###############################################################################
# 4. Clean old cross-GPU results (IMPORTANT: avoid mixing results)
###############################################################################
echo ""
echo "[$(date '+%H:%M:%S')] Cleaning old results to avoid cross-GPU contamination..."
CONFIRM_OLD=$(find "${CONFIRM}" -name cv_report.json 2>/dev/null | wc -l)
SHUFFLE_OLD=$(find "${SHUFFLE}" -name cv_report.json 2>/dev/null | wc -l)
echo "  Old confirmatory results: ${CONFIRM_OLD}"
echo "  Old shuffle results:      ${SHUFFLE_OLD}"

rm -rf "${CONFIRM:?}"/* "${SHUFFLE:?}"/*

echo "  Cleaned."
echo ""

###############################################################################
# 5. Signal handling — graceful shutdown on SLURM preemption/timeout
###############################################################################
# WORKER_PID will be set before each phase
WORKER_PID=""

cleanup() {
    echo ""
    echo "[$(date '+%H:%M:%S')] Received signal — initiating graceful shutdown..."
    # Kill the progress reporter first
    kill "${PROGRESS_PID}" 2>/dev/null
    # Kill the Python worker process group
    if [ -n "${WORKER_PID}" ] && kill -0 "${WORKER_PID}" 2>/dev/null; then
        echo "  Sending SIGTERM to worker PID ${WORKER_PID} and children..."
        kill -TERM -"${WORKER_PID}" 2>/dev/null || kill -TERM "${WORKER_PID}" 2>/dev/null
        # Wait up to 60s for graceful save
        for i in $(seq 1 60); do
            kill -0 "${WORKER_PID}" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "${WORKER_PID}" 2>/dev/null; then
            echo "  Force-killing worker..."
            kill -9 -"${WORKER_PID}" 2>/dev/null || kill -9 "${WORKER_PID}" 2>/dev/null
        fi
    fi
    # Final count
    CONFIRM_DONE=$(find "${CONFIRM}" -name cv_report.json 2>/dev/null | wc -l)
    SHUFFLE_DONE=$(find "${SHUFFLE}" -name cv_report.json 2>/dev/null | wc -l)
    echo "  Confirmatory: ${CONFIRM_DONE}/150"
    echo "  Shuffle ctrl: ${SHUFFLE_DONE}/30"
    # Clean RAM disk
    rm -rf "${SHM_DATA}" 2>/dev/null
    echo "  RAM disk cleaned."
    echo "[$(date '+%H:%M:%S')] Cleanup done. Results are resumable."
    exit 0
}
trap cleanup SIGTERM SIGINT SIGHUP

###############################################################################
# 6. Progress reporter (background, prints every 5 min)
###############################################################################
progress_reporter() {
    local start_time=$(date +%s)
    while true; do
        sleep 300  # 5 minutes
        local now=$(date +%s)
        local elapsed=$(( (now - start_time) / 60 ))
        local confirm_n=$(find "${CONFIRM}" -name cv_report.json 2>/dev/null | wc -l)
        local shuffle_n=$(find "${SHUFFLE}" -name cv_report.json 2>/dev/null | wc -l)
        local total=$((confirm_n + shuffle_n))
        echo "[$(date '+%H:%M:%S')] PROGRESS: ${total}/180 (confirm=${confirm_n}/150, shuffle=${shuffle_n}/30) elapsed=${elapsed}min"

        # Estimate remaining time
        if [ "${total}" -gt 0 ]; then
            local elapsed_s=$((now - start_time))
            local per_exp=$((elapsed_s / total))
            local remaining=$(( (180 - total) * per_exp / 60 ))
            echo "  Rate: ~${per_exp}s/exp, ETA: ~${remaining}min remaining"
        fi
    done
}
progress_reporter &
PROGRESS_PID=$!

###############################################################################
# 7. Phase 1: Confirmatory study (150 experiments)
#    5 lambda x 3 models x 2 datasets x 5 seeds = 150
###############################################################################
echo "[$(date '+%H:%M:%S')] === PHASE 1: Confirmatory Study (150 experiments) ==="
echo ""

python3 "${SCRIPT}" \
    --machine nano5 \
    --data-dir "${DATA}" \
    --output-dir "${CONFIRM}" \
    >> "${LOGDIR}/pinn_confirmatory_phase1_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
echo "Phase 1 worker PID: ${WORKER_PID}"
echo "Phase 1 log: ${LOGDIR}/pinn_confirmatory_phase1_${SLURM_JOB_ID}.log"

# Tail the log so SLURM output captures it too
tail -f "${LOGDIR}/pinn_confirmatory_phase1_${SLURM_JOB_ID}.log" --pid="${WORKER_PID}" 2>/dev/null &
TAIL_PID=$!

wait "${WORKER_PID}"
PHASE1_EXIT=$?
kill "${TAIL_PID}" 2>/dev/null
PHASE1_DONE=$(find "${CONFIRM}" -name cv_report.json 2>/dev/null | wc -l)
echo ""
echo "[$(date '+%H:%M:%S')] Phase 1 done (exit=${PHASE1_EXIT}): ${PHASE1_DONE}/150 results"
echo ""

###############################################################################
# 8. Phase 2: Shuffle control (30 experiments)
#    lambda=0 x 3 models x 2 datasets x 5 seeds = 30, shuffle=OFF
###############################################################################
echo "[$(date '+%H:%M:%S')] === PHASE 2: Shuffle Control (30 experiments) ==="
echo ""

python3 "${SCRIPT}" \
    --machine nano5 \
    --data-dir "${DATA}" \
    --output-dir "${SHUFFLE}" \
    --lambda 0 \
    --no-shuffle \
    >> "${LOGDIR}/pinn_shuffle_phase2_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
echo "Phase 2 worker PID: ${WORKER_PID}"
echo "Phase 2 log: ${LOGDIR}/pinn_shuffle_phase2_${SLURM_JOB_ID}.log"

tail -f "${LOGDIR}/pinn_shuffle_phase2_${SLURM_JOB_ID}.log" --pid="${WORKER_PID}" 2>/dev/null &
TAIL_PID=$!

wait "${WORKER_PID}"
PHASE2_EXIT=$?
kill "${TAIL_PID}" 2>/dev/null
SHUFFLE_DONE=$(find "${SHUFFLE}" -name cv_report.json 2>/dev/null | wc -l)
echo ""
echo "[$(date '+%H:%M:%S')] Phase 2 done (exit=${PHASE2_EXIT}): ${SHUFFLE_DONE}/30 results"
echo ""

###############################################################################
# 9. Kill progress reporter
###############################################################################
kill "${PROGRESS_PID}" 2>/dev/null
wait "${PROGRESS_PID}" 2>/dev/null

###############################################################################
# 10. Final report
###############################################################################
echo "============================================================"
echo "PINN Confirmatory Study — FINAL REPORT"
echo "============================================================"
echo "Job ID:    ${SLURM_JOB_ID}"
echo "Node:      ${SLURMD_NODENAME:-unknown}"
echo "Completed: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "--- Confirmatory (Phase 1): ${PHASE1_DONE}/150 ---"
for model in lstm tcn transformer; do
    for ds in euroc tumvi; do
        COUNT=$(find "${CONFIRM}" -name cv_report.json -path "*/${model}_${ds}_*" 2>/dev/null | wc -l)
        echo "  ${model} x ${ds}: ${COUNT}/25"
    done
done
echo ""
echo "--- Shuffle Control (Phase 2): ${SHUFFLE_DONE}/30 ---"
for model in lstm tcn transformer; do
    for ds in euroc tumvi; do
        COUNT=$(find "${SHUFFLE}" -name cv_report.json -path "*/${model}_${ds}_*" 2>/dev/null | wc -l)
        echo "  ${model} x ${ds}: ${COUNT}/5"
    done
done
echo ""
echo "TOTAL: $((PHASE1_DONE + SHUFFLE_DONE))/180"
echo "============================================================"

# Save machine-readable summary
python3 -c "
import json, os
from pathlib import Path

def collect_results(output_dir):
    results = {}
    for cv in sorted(Path(output_dir).glob('*/cv_report.json')):
        exp_id = cv.parent.name
        try:
            data = json.loads(cv.read_text())
            results[exp_id] = {
                'global_imp': data.get('global_improvement_pct'),
                'mean_err': data.get('mean_final_error_deg'),
                'lambda': data.get('pinn_lambda'),
                'model': data.get('pinn_model'),
                'dataset': data.get('pinn_dataset'),
                'seed': data.get('pinn_seed'),
            }
        except Exception:
            results[exp_id] = {'error': 'parse_failed'}
    return results

confirm_results = collect_results('${CONFIRM}')
shuffle_results = collect_results('${SHUFFLE}')

summary = {
    'job_id': '${SLURM_JOB_ID}',
    'node': '${SLURMD_NODENAME:-unknown}',
    'design': 'single_gpu',
    'confirmatory': {'total': len(confirm_results), 'target': 150, 'results': confirm_results},
    'shuffle_control': {'total': len(shuffle_results), 'target': 30, 'results': shuffle_results},
    'grand_total': len(confirm_results) + len(shuffle_results),
}

out_path = Path('${LOGDIR}') / f'pinn_final_summary_${SLURM_JOB_ID}.json'
out_path.write_text(json.dumps(summary, indent=2))
print(f'Final summary saved: {out_path}')
" 2>&1

echo ""
# Clean RAM disk
rm -rf "${SHM_DATA}" 2>/dev/null
echo "RAM disk cleaned."
echo "Done."
