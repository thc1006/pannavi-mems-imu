#!/bin/bash
###############################################################################
# SLURM batch script — Supplementary Experiments (NANO5 H100)
#
# Group A: Statistical power boost (N=5->17, 12 new seeds)
#   4 models x 2 datasets x ts=True x 12 seeds = 96 experiments
#
# Group C: Room1 exclusion study
#   4 models x TUM-VI(rooms2-6) x ts=True x 5 seeds = 20 experiments
#
# Total: 116 experiments on single GPU
#
# Usage:
#   cd /work/hctsai1006/mems && sbatch scripts/slurm_supplementary_nano5.sh
###############################################################################

#SBATCH --job-name=supp-power-r1
#SBATCH --partition=normal
#SBATCH --account=acd114172
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/work/hctsai1006/mems/logs/supp_%j.out
#SBATCH --error=/work/hctsai1006/mems/logs/supp_%j.err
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
LOGDIR="${WORK}/logs"
SCRIPT="${WORK}/scripts/run_unified_baseline.py"

OUTPUT_A="${WORK}/runs/supp_power_nano5"
OUTPUT_C="${WORK}/runs/room1_exclusion_nano5"

mkdir -p "${LOGDIR}" "${OUTPUT_A}" "${OUTPUT_C}"

###############################################################################
# 2. Environment
###############################################################################
module purge
module load cuda/12.4

ln -sf /usr/bin/python3.11 "${VENV}/bin/python3"
ln -sf /usr/bin/python3.11 "${VENV}/bin/python"

source "${VENV}/bin/activate"

export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

###############################################################################
# 2b. Copy data to /dev/shm (RAM disk)
###############################################################################
SHM_DATA="/dev/shm/supp_data_${SLURM_JOB_ID}"
mkdir -p "${SHM_DATA}"
cp "${DATA}"/euroc_V*.npz "${SHM_DATA}/"
cp "${DATA}"/tumvi_room*.npz "${SHM_DATA}/"
echo "Data copied to RAM disk: ${SHM_DATA} ($(du -sh ${SHM_DATA} | cut -f1))"
DATA="${SHM_DATA}"

###############################################################################
# 3. Verify environment
###############################################################################
echo "============================================================"
echo "Supplementary Experiments — NANO5 H100"
echo "Job: ${SLURM_JOB_ID}  Node: ${SLURMD_NODENAME:-unknown}"
echo "Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo "Python:     $(python3 --version 2>&1)"
echo "PyTorch:    $(python3 -c 'import torch; print(torch.__version__)' 2>&1)"
echo "CUDA avail: $(python3 -c 'import torch; print(torch.cuda.is_available())' 2>&1)"
echo "GPU info:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader 2>/dev/null
echo ""

GPU_COUNT=$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)
if [ "${GPU_COUNT}" -ne 1 ]; then
    echo "WARNING: Expected 1 GPU, got ${GPU_COUNT}. Forcing CUDA_VISIBLE_DEVICES=0"
    export CUDA_VISIBLE_DEVICES=0
fi

# Verify data files
MISSING=0
for seq in V1_02 V1_03 V2_01 V2_02 V2_03; do
    [ -f "${DATA}/euroc_${seq}.npz" ] || { echo "MISSING: euroc_${seq}.npz"; MISSING=1; }
done
for room in room1 room2 room3 room4 room5 room6; do
    [ -f "${DATA}/tumvi_${room}.npz" ] || { echo "MISSING: tumvi_${room}.npz"; MISSING=1; }
done
if [ "${MISSING}" -eq 1 ]; then
    echo "ERROR: Missing data files. Aborting."
    rm -rf "${SHM_DATA}" 2>/dev/null
    exit 1
fi
echo "Data check: all npz files present."
echo "============================================================"
echo ""

###############################################################################
# 4. Signal handling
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
            kill -9 -"${WORKER_PID}" 2>/dev/null || kill -9 "${WORKER_PID}" 2>/dev/null
        fi
    fi
    DONE_A=$(find "${OUTPUT_A}" -name cv_report.json 2>/dev/null | wc -l)
    DONE_C=$(find "${OUTPUT_C}" -name cv_report.json 2>/dev/null | wc -l)
    echo "  Group A: ${DONE_A}/96, Group C: ${DONE_C}/20"
    rm -rf "${SHM_DATA}" 2>/dev/null
    echo "  RAM disk cleaned."
    echo "[$(date '+%H:%M:%S')] Cleanup done. Results are resumable."
    exit 0
}
trap cleanup SIGTERM SIGINT SIGHUP

###############################################################################
# 5. Progress reporter
###############################################################################
progress_reporter() {
    local start_time=$(date +%s)
    while true; do
        sleep 300
        local now=$(date +%s)
        local elapsed=$(( (now - start_time) / 60 ))
        local n_a=$(find "${OUTPUT_A}" -name cv_report.json 2>/dev/null | wc -l)
        local n_c=$(find "${OUTPUT_C}" -name cv_report.json 2>/dev/null | wc -l)
        local n_total=$((n_a + n_c))
        echo "[$(date '+%H:%M:%S')] PROGRESS: A=${n_a}/96 C=${n_c}/20 total=${n_total}/116 elapsed=${elapsed}min"
    done
}
progress_reporter &
PROGRESS_PID=$!

###############################################################################
# 6. Group A: Statistical Power Boost (96 experiments)
#    12 new seeds x 4 models x 2 datasets x ts=True
###############################################################################
NEW_SEEDS="7,13,99,256,512,777,1234,1999,3141,4242,8888,9999"

echo "[$(date '+%H:%M:%S')] === Group A: Statistical Power (96 experiments) ==="
echo "  Seeds: ${NEW_SEEDS}"
echo "  Output: ${OUTPUT_A}"
echo ""

python3 "${SCRIPT}" \
    --machine nano5 \
    --phase main \
    --temporal-split true \
    --seeds "${NEW_SEEDS}" \
    --batch-size 4096 \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_A}" \
    >> "${LOGDIR}/supp_groupA_nano5_${SLURM_JOB_ID}.log" 2>&1
GROUP_A_EXIT=$?

DONE_A=$(find "${OUTPUT_A}" -name cv_report.json 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group A done: ${DONE_A}/96 (exit=${GROUP_A_EXIT})"
echo ""

###############################################################################
# 7. Group C: Room1 Exclusion (20 experiments)
#    4 models x TUM-VI(rooms2-6) x ts=True x 5 original seeds
###############################################################################
ORIG_SEEDS="42,123,314,2024,31415"

echo "[$(date '+%H:%M:%S')] === Group C: Room1 Exclusion (20 experiments) ==="
echo "  Seeds: ${ORIG_SEEDS}"
echo "  Exclude: room1"
echo "  Output: ${OUTPUT_C}"
echo ""

python3 "${SCRIPT}" \
    --machine nano5 \
    --phase main \
    --temporal-split true \
    --dataset tumvi \
    --seeds "${ORIG_SEEDS}" \
    --exclude-rooms room1 \
    --batch-size 4096 \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_C}" \
    >> "${LOGDIR}/supp_groupC_nano5_${SLURM_JOB_ID}.log" 2>&1
GROUP_C_EXIT=$?

DONE_C=$(find "${OUTPUT_C}" -name cv_report.json 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group C done: ${DONE_C}/20 (exit=${GROUP_C_EXIT})"

###############################################################################
# 8. Final report
###############################################################################
kill "${PROGRESS_PID}" 2>/dev/null
wait "${PROGRESS_PID}" 2>/dev/null

TOTAL_A=$(find "${OUTPUT_A}" -name cv_report.json 2>/dev/null | wc -l)
TOTAL_C=$(find "${OUTPUT_C}" -name cv_report.json 2>/dev/null | wc -l)
TOTAL=$((TOTAL_A + TOTAL_C))

echo ""
echo "============================================================"
echo "Supplementary Experiments — FINAL REPORT"
echo "============================================================"
echo "Job ID:    ${SLURM_JOB_ID}"
echo "Node:      ${SLURMD_NODENAME:-unknown}"
echo "Completed: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "Group A (Power Boost):    ${TOTAL_A}/96"
echo "Group C (Room1 Excl):     ${TOTAL_C}/20"
echo "TOTAL:                    ${TOTAL}/116"
echo ""
echo "--- Group A by model x dataset ---"
for model in mlp lstm tcn transformer; do
    for ds in euroc tumvi; do
        COUNT=$(find "${OUTPUT_A}" -name cv_report.json -path "*/${model}_${ds}_*" 2>/dev/null | wc -l)
        echo "  ${model} x ${ds}: ${COUNT}/12"
    done
done
echo ""
echo "--- Group C by model ---"
for model in mlp lstm tcn transformer; do
    COUNT=$(find "${OUTPUT_C}" -name cv_report.json -path "*/${model}_*" 2>/dev/null | wc -l)
    echo "  ${model} x tumvi(noR1): ${COUNT}/5"
done
echo "============================================================"

rm -rf "${SHM_DATA}" 2>/dev/null
echo "RAM disk cleaned. Done."
