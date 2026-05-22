#!/bin/bash
###############################################################################
# SLURM batch script — Paper Upgrade Experiments (NANO5 H100)
#
# Group D: ts=False, 12 new seeds (96 experiments)
#   4 models x 2 datasets x ts=False x 12 seeds
#
# Group E: OOD gating, 5 seeds (40 experiments)
#   4 models x 2 datasets x ts=True x 5 seeds x OOD=ON
#
# Group F: Loss function ablation, 5 seeds (80 experiments)
#   4 models x 2 datasets x ts=True x 5 seeds x {huber, l1}
#
# Group G: Transformer ablation, 5 seeds (40 experiments)
#   {seq50, small} x 2 datasets x {mse, huber} x noOOD x 5 seeds
#
# Total: 256 experiments on single GPU
#
# Usage:
#   cd /work/hctsai1006/mems && sbatch scripts/slurm_paper_upgrade_nano5.sh
###############################################################################

#SBATCH --job-name=paper-upgrade
#SBATCH --partition=normal
#SBATCH --account=acd114172
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/work/hctsai1006/mems/logs/paper_upgrade_%j.out
#SBATCH --error=/work/hctsai1006/mems/logs/paper_upgrade_%j.err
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
UNIFIED="${WORK}/scripts/run_unified_baseline.py"
TRANS="${WORK}/scripts/run_transformer_benchmark.py"

OUTPUT_D="${WORK}/runs/ts_false_nano5"
OUTPUT_E="${WORK}/runs/ood_nano5"
OUTPUT_F="${WORK}/runs/loss_nano5"
OUTPUT_G="${WORK}/runs/trans_ablation_nano5"

mkdir -p "${LOGDIR}" "${OUTPUT_D}" "${OUTPUT_E}" "${OUTPUT_F}" "${OUTPUT_G}"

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
SHM_DATA="/dev/shm/paper_upgrade_${SLURM_JOB_ID}"
mkdir -p "${SHM_DATA}"
cp "${DATA}"/euroc_V*.npz "${SHM_DATA}/"
cp "${DATA}"/tumvi_room*.npz "${SHM_DATA}/"
echo "Data copied to RAM disk: ${SHM_DATA} ($(du -sh ${SHM_DATA} | cut -f1))"
DATA="${SHM_DATA}"

###############################################################################
# 3. Verify environment
###############################################################################
echo "============================================================"
echo "Paper Upgrade Experiments — NANO5 H100"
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
    DONE_D=$(find "${OUTPUT_D}" -name cv_report.json 2>/dev/null | wc -l)
    DONE_E=$(find "${OUTPUT_E}" -name cv_report.json 2>/dev/null | wc -l)
    DONE_F=$(find "${OUTPUT_F}" -name cv_report.json 2>/dev/null | wc -l)
    DONE_G=$(find "${OUTPUT_G}" -name cv_report.json 2>/dev/null | wc -l)
    echo "  Group D: ${DONE_D}/96, E: ${DONE_E}/40, F: ${DONE_F}/80, G: ${DONE_G}/40"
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
        local n_d=$(find "${OUTPUT_D}" -name cv_report.json 2>/dev/null | wc -l)
        local n_e=$(find "${OUTPUT_E}" -name cv_report.json 2>/dev/null | wc -l)
        local n_f=$(find "${OUTPUT_F}" -name cv_report.json 2>/dev/null | wc -l)
        local n_g=$(find "${OUTPUT_G}" -name cv_report.json 2>/dev/null | wc -l)
        local n_total=$((n_d + n_e + n_f + n_g))
        echo "[$(date '+%H:%M:%S')] PROGRESS: D=${n_d}/96 E=${n_e}/40 F=${n_f}/80 G=${n_g}/40 total=${n_total}/256 elapsed=${elapsed}min"
    done
}
progress_reporter &
PROGRESS_PID=$!

###############################################################################
# 6. Group D: ts=False, 12 new seeds (96 experiments)
#    4 models x 2 datasets x ts=False x 12 seeds
###############################################################################
NEW_SEEDS="7,13,99,256,512,777,1234,1999,3141,4242,8888,9999"

echo "[$(date '+%H:%M:%S')] === Group D: ts=False (96 experiments) ==="
echo "  Seeds: ${NEW_SEEDS}"
echo "  Output: ${OUTPUT_D}"
echo ""

python3 "${UNIFIED}" \
    --machine nano5 \
    --phase main \
    --temporal-split false \
    --seeds "${NEW_SEEDS}" \
    --batch-size 4096 \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_D}" \
    >> "${LOGDIR}/paper_groupD_nano5_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
wait "${WORKER_PID}"
GROUP_D_EXIT=$?

DONE_D=$(find "${OUTPUT_D}" -name cv_report.json 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group D done: ${DONE_D}/96 (exit=${GROUP_D_EXIT})"
echo ""

###############################################################################
# 7. Group E: OOD gating, 5 seeds (40 experiments)
#    4 models x 2 datasets x ts=True x 5 seeds x OOD=ON
###############################################################################
ORIG_SEEDS="42,123,314,2024,31415"

echo "[$(date '+%H:%M:%S')] === Group E: OOD Gating (40 experiments) ==="
echo "  Seeds: ${ORIG_SEEDS}"
echo "  OOD: enabled"
echo "  Output: ${OUTPUT_E}"
echo ""

python3 "${UNIFIED}" \
    --machine nano5 \
    --phase main \
    --temporal-split true \
    --seeds "${ORIG_SEEDS}" \
    --batch-size 4096 \
    --enable-ood-gate \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_E}" \
    >> "${LOGDIR}/paper_groupE_nano5_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
wait "${WORKER_PID}"
GROUP_E_EXIT=$?

DONE_E=$(find "${OUTPUT_E}" -name cv_report.json 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group E done: ${DONE_E}/40 (exit=${GROUP_E_EXIT})"
echo ""

###############################################################################
# 8. Group F: Loss function ablation, 5 seeds (80 experiments)
#    4 models x 2 datasets x ts=True x 5 seeds x {huber, l1}
###############################################################################
echo "[$(date '+%H:%M:%S')] === Group F: Loss Ablation — Huber (40 experiments) ==="
echo "  Seeds: ${ORIG_SEEDS}"
echo "  Loss: huber (delta=0.005)"
echo "  Output: ${OUTPUT_F}"
echo ""

python3 "${UNIFIED}" \
    --machine nano5 \
    --phase main \
    --temporal-split true \
    --seeds "${ORIG_SEEDS}" \
    --batch-size 4096 \
    --loss-fn huber \
    --huber-delta 0.005 \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_F}" \
    >> "${LOGDIR}/paper_groupF_huber_nano5_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
wait "${WORKER_PID}"
GROUP_F1_EXIT=$?

DONE_F1=$(find "${OUTPUT_F}" -name cv_report.json 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group F (Huber) done: ${DONE_F1} (exit=${GROUP_F1_EXIT})"
echo ""

echo "[$(date '+%H:%M:%S')] === Group F: Loss Ablation — L1 (40 experiments) ==="
echo "  Seeds: ${ORIG_SEEDS}"
echo "  Loss: l1"
echo "  Output: ${OUTPUT_F}"
echo ""

python3 "${UNIFIED}" \
    --machine nano5 \
    --phase main \
    --temporal-split true \
    --seeds "${ORIG_SEEDS}" \
    --batch-size 4096 \
    --loss-fn l1 \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_F}" \
    >> "${LOGDIR}/paper_groupF_l1_nano5_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
wait "${WORKER_PID}"
GROUP_F2_EXIT=$?

DONE_F=$(find "${OUTPUT_F}" -name cv_report.json 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group F (total) done: ${DONE_F}/80 (exit Huber=${GROUP_F1_EXIT}, L1=${GROUP_F2_EXIT})"
echo ""

###############################################################################
# 9. Group G: Transformer ablation, 5 seeds (40 experiments)
#    {seq50, small} x 2 datasets x {mse, huber} x noOOD x 5 seeds
###############################################################################
echo "[$(date '+%H:%M:%S')] === Group G: Transformer Ablation — seq50 (20 experiments) ==="
echo "  Variant: seq50"
echo "  Output: ${OUTPUT_G}"
echo ""

python3 "${TRANS}" \
    --machine nano5 \
    --variant seq50 \
    --include-huber \
    --ood no \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_G}" \
    >> "${LOGDIR}/paper_groupG_seq50_nano5_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
wait "${WORKER_PID}"
GROUP_G1_EXIT=$?

DONE_G1=$(find "${OUTPUT_G}" -name cv_report.json -path "*seq50*" 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group G (seq50) done: ${DONE_G1} (exit=${GROUP_G1_EXIT})"
echo ""

echo "[$(date '+%H:%M:%S')] === Group G: Transformer Ablation — small (20 experiments) ==="
echo "  Variant: small"
echo "  Output: ${OUTPUT_G}"
echo ""

python3 "${TRANS}" \
    --machine nano5 \
    --variant small \
    --include-huber \
    --ood no \
    --data-dir "${DATA}" \
    --output-dir "${OUTPUT_G}" \
    >> "${LOGDIR}/paper_groupG_small_nano5_${SLURM_JOB_ID}.log" 2>&1 &
WORKER_PID=$!
wait "${WORKER_PID}"
GROUP_G2_EXIT=$?

DONE_G=$(find "${OUTPUT_G}" -name cv_report.json 2>/dev/null | wc -l)
echo "[$(date '+%H:%M:%S')] Group G (total) done: ${DONE_G}/40 (exit seq50=${GROUP_G1_EXIT}, small=${GROUP_G2_EXIT})"

###############################################################################
# 10. Final report
###############################################################################
kill "${PROGRESS_PID}" 2>/dev/null
wait "${PROGRESS_PID}" 2>/dev/null

TOTAL_D=$(find "${OUTPUT_D}" -name cv_report.json 2>/dev/null | wc -l)
TOTAL_E=$(find "${OUTPUT_E}" -name cv_report.json 2>/dev/null | wc -l)
TOTAL_F=$(find "${OUTPUT_F}" -name cv_report.json 2>/dev/null | wc -l)
TOTAL_G=$(find "${OUTPUT_G}" -name cv_report.json 2>/dev/null | wc -l)
TOTAL=$((TOTAL_D + TOTAL_E + TOTAL_F + TOTAL_G))

echo ""
echo "============================================================"
echo "Paper Upgrade Experiments — FINAL REPORT"
echo "============================================================"
echo "Job ID:    ${SLURM_JOB_ID}"
echo "Node:      ${SLURMD_NODENAME:-unknown}"
echo "Completed: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "Group D (ts=False):       ${TOTAL_D}/96"
echo "Group E (OOD gating):     ${TOTAL_E}/40"
echo "Group F (Loss ablation):  ${TOTAL_F}/80"
echo "Group G (Trans ablation): ${TOTAL_G}/40"
echo "TOTAL:                    ${TOTAL}/256"
echo ""
echo "--- Group D by model x dataset ---"
for model in mlp lstm tcn transformer; do
    for ds in euroc tumvi; do
        COUNT=$(find "${OUTPUT_D}" -name cv_report.json -path "*/${model}_${ds}_*" 2>/dev/null | wc -l)
        echo "  ${model} x ${ds}: ${COUNT}/12"
    done
done
echo ""
echo "--- Group E by model x dataset ---"
for model in mlp lstm tcn transformer; do
    for ds in euroc tumvi; do
        COUNT=$(find "${OUTPUT_E}" -name cv_report.json -path "*/${model}_${ds}_*" 2>/dev/null | wc -l)
        echo "  ${model} x ${ds} (OOD): ${COUNT}/5"
    done
done
echo ""
echo "--- Group F by loss x model ---"
for loss in huber l1; do
    for model in mlp lstm tcn transformer; do
        COUNT=$(find "${OUTPUT_F}" -name cv_report.json -path "*/${model}_*_${loss}_*" 2>/dev/null | wc -l)
        echo "  ${model} x ${loss}: ${COUNT}/10"
    done
done
echo ""
echo "--- Group G by variant ---"
for variant in seq50 small; do
    COUNT=$(find "${OUTPUT_G}" -name cv_report.json -path "*${variant}*" 2>/dev/null | wc -l)
    echo "  transformer_${variant}: ${COUNT}/20"
done
echo "============================================================"

rm -rf "${SHM_DATA}" 2>/dev/null
echo "RAM disk cleaned. Done."
