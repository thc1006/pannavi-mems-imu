#!/bin/bash
###############################################################################
# SLURM batch script — Unified Baseline Re-run (SINGLE GPU design)
#
# CRITICAL: All 100 experiments MUST run on the SAME GPU.
#           This eliminates cross-GPU variance (sigma=15.47pp).
#
# Cluster: NCHC NANO5 (H100 PCIe 80GB)
# Strategy: 1 GPU, 10 parallel Python workers (10 x ~7GB + 2GB ctx = 72GB < 80GB)
#
# Usage:
#   cd /work/hctsai1006/mems && sbatch scripts/slurm_unified_baseline.sh
###############################################################################

#SBATCH --job-name=unified-baseline
#SBATCH --partition=normal
#SBATCH --account=acd114172
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/work/hctsai1006/mems/logs/unified_%j.out
#SBATCH --error=/work/hctsai1006/mems/logs/unified_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --signal=B:SIGTERM@300

###############################################################################
# 0. Safety settings
###############################################################################
set -uo pipefail

###############################################################################
# 1. Directories
###############################################################################
WORK="/work/hctsai1006/mems"
VENV="${WORK}/env"
DATA="${WORK}/data"
OUTPUT="${WORK}/runs/unified_baseline_nano5"
LOGDIR="${WORK}/logs"
SCRIPT="${WORK}/scripts/run_unified_baseline.py"

mkdir -p "${LOGDIR}" "${OUTPUT}"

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
# 8 parallel workers on 12 CPUs: avoid thread oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

###############################################################################
# 2b. Copy data to /dev/shm (RAM disk) for zero-latency I/O
###############################################################################
SHM_DATA="/dev/shm/unified_data_${SLURM_JOB_ID}"
mkdir -p "${SHM_DATA}"
# Copy all needed npz (euroc + tumvi plain + tumvi gtsam)
cp "${DATA}"/euroc_V*.npz "${SHM_DATA}/"
cp "${DATA}"/tumvi_room*.npz "${SHM_DATA}/"
echo "Data copied to RAM disk: ${SHM_DATA} ($(du -sh ${SHM_DATA} | cut -f1))"
DATA="${SHM_DATA}"

###############################################################################
# 3. Verify environment
###############################################################################
echo "============================================================"
echo "Unified Baseline Re-run — SINGLE GPU Design (NANO5 H100)"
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

# Verify EXACTLY 1 GPU visible
GPU_COUNT=$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)
if [ "${GPU_COUNT}" -ne 1 ]; then
    echo "WARNING: Expected 1 GPU, got ${GPU_COUNT}."
    echo "Forcing CUDA_VISIBLE_DEVICES=0 to ensure single-GPU."
    export CUDA_VISIBLE_DEVICES=0
fi

# Verify data files: 5 euroc + 6 tumvi plain + 6 tumvi gtsam = 17
MISSING=0
for seq in V1_02 V1_03 V2_01 V2_02 V2_03; do
    [ -f "${DATA}/euroc_${seq}.npz" ] || { echo "MISSING: euroc_${seq}.npz"; MISSING=1; }
done
for room in room1 room2 room3 room4 room5 room6; do
    [ -f "${DATA}/tumvi_${room}.npz" ] || { echo "MISSING: tumvi_${room}.npz"; MISSING=1; }
    [ -f "${DATA}/tumvi_${room}_gtsam.npz" ] || { echo "MISSING: tumvi_${room}_gtsam.npz"; MISSING=1; }
done
if [ "${MISSING}" -eq 1 ]; then
    echo "ERROR: Missing data files. Aborting."
    rm -rf "${SHM_DATA}" 2>/dev/null
    exit 1
fi
echo "Data check: all 17 npz files present."
echo "Output:     ${OUTPUT}"
echo "Parallel:   10 workers | Batch: 4096 | Phase: all (100 exp)"
echo "============================================================"
echo ""

###############################################################################
# 4. Signal handling — graceful shutdown
###############################################################################
WORKER_PID=""

cleanup() {
    echo ""
    echo "[$(date '+%H:%M:%S')] Received signal — initiating graceful shutdown..."
    kill "${PROGRESS_PID}" 2>/dev/null
    if [ -n "${WORKER_PID}" ] && kill -0 "${WORKER_PID}" 2>/dev/null; then
        echo "  Sending SIGTERM to worker PID ${WORKER_PID}..."
        kill -TERM -"${WORKER_PID}" 2>/dev/null || kill -TERM "${WORKER_PID}" 2>/dev/null
        for i in $(seq 1 60); do
            kill -0 "${WORKER_PID}" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "${WORKER_PID}" 2>/dev/null; then
            echo "  Force-killing worker..."
            kill -9 -"${WORKER_PID}" 2>/dev/null || kill -9 "${WORKER_PID}" 2>/dev/null
        fi
    fi
    DONE=$(find "${OUTPUT}" -name cv_report.json 2>/dev/null | wc -l)
    echo "  Completed: ${DONE}/100"
    rm -rf "${SHM_DATA}" 2>/dev/null
    echo "  RAM disk cleaned."
    echo "[$(date '+%H:%M:%S')] Cleanup done. Results are resumable."
    exit 0
}
trap cleanup SIGTERM SIGINT SIGHUP

###############################################################################
# 5. Progress reporter (background, prints every 5 min)
###############################################################################
progress_reporter() {
    local start_time=$(date +%s)
    while true; do
        sleep 300
        local now=$(date +%s)
        local elapsed=$(( (now - start_time) / 60 ))
        local n_done=$(find "${OUTPUT}" -name cv_report.json 2>/dev/null | wc -l)
        echo "[$(date '+%H:%M:%S')] PROGRESS: ${n_done}/100 elapsed=${elapsed}min"
        if [ "${n_done}" -gt 0 ]; then
            local elapsed_s=$((now - start_time))
            local per_exp=$((elapsed_s / n_done))
            local remaining=$(( (100 - n_done) * per_exp / 60 ))
            echo "  Rate: ~${per_exp}s/exp, ETA: ~${remaining}min remaining"
        fi
    done
}
progress_reporter &
PROGRESS_PID=$!

###############################################################################
# 6. Run all 100 experiments (Phase 1 main + Phase 2 label)
###############################################################################
echo "[$(date '+%H:%M:%S')] Starting unified baseline: 100 experiments"
echo "  parallel_jobs=10, batch_size=4096 (matching 5090)"
echo ""

python3 "${SCRIPT}" \
    --machine nano5 \
    --phase all \
    --parallel-jobs 10 \
    --batch-size 4096 \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT}" \
    >> "${LOGDIR}/unified_baseline_nano5_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
echo "Worker PID: ${WORKER_PID}"
echo "Log: ${LOGDIR}/unified_baseline_nano5_${SLURM_JOB_ID}.log"

tail -f "${LOGDIR}/unified_baseline_nano5_${SLURM_JOB_ID}.log" --pid="${WORKER_PID}" 2>/dev/null &
TAIL_PID=$!

wait "${WORKER_PID}"
EXIT_CODE=$?
kill "${TAIL_PID}" 2>/dev/null

###############################################################################
# 7. Final report
###############################################################################
kill "${PROGRESS_PID}" 2>/dev/null
wait "${PROGRESS_PID}" 2>/dev/null

TOTAL_DONE=$(find "${OUTPUT}" -name cv_report.json 2>/dev/null | wc -l)

echo ""
echo "============================================================"
echo "Unified Baseline — FINAL REPORT"
echo "============================================================"
echo "Job ID:    ${SLURM_JOB_ID}"
echo "Node:      ${SLURMD_NODENAME:-unknown}"
echo "Exit code: ${EXIT_CODE}"
echo "Completed: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "--- Results by model x dataset ---"
for model in mlp lstm tcn transformer; do
    for ds in euroc tumvi; do
        COUNT=$(find "${OUTPUT}" -name cv_report.json -path "*/${model}_${ds}_*" 2>/dev/null | wc -l)
        echo "  ${model} x ${ds}: ${COUNT}"
    done
done
GTSAM_COUNT=$(find "${OUTPUT}" -name cv_report.json -path "*_gtsam_*" 2>/dev/null | wc -l)
echo ""
echo "  GTSAM label ablation: ${GTSAM_COUNT}/20"
echo ""
echo "TOTAL: ${TOTAL_DONE}/100"
echo "============================================================"

# Clean RAM disk
rm -rf "${SHM_DATA}" 2>/dev/null
echo "RAM disk cleaned."
echo "Done."
