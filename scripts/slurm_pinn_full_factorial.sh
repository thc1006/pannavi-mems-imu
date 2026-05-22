#!/bin/bash
###############################################################################
# SLURM: Full 2×2 Factorial (PINN × Shuffle) on NCHC NANO5
#
# 180 experiments total:
#   Phase 1: 150 pinn_confirmatory (A + D conditions)
#   Phase 2:  30 pinn_shuffle_control (B condition)
#
# Hardware: 1 node, 8× H100 PCIe 80GB
# Strategy: 8 GPUs, each runs 3 parallel experiments (24 concurrent)
#           Transformer gets 4 GPUs (slowest), LSTM/TCN get 2 each
#           Each GPU runs both Phase 1 and Phase 2 for its assigned combos
#
# Expected wall time: ~1-2 hours on H100
###############################################################################

#SBATCH --job-name=pinn-factorial
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --mem=512G
#SBATCH --time=06:00:00
#SBATCH --output=/work/hctsai1006/mems/logs/factorial_%j.out
#SBATCH --error=/work/hctsai1006/mems/logs/factorial_%j.err
#SBATCH --account=acd114172
#SBATCH --mail-type=END,FAIL

set -uo pipefail

###############################################################################
# Paths
###############################################################################
WORK="/work/hctsai1006/mems"
VENV="${WORK}/env"
DATA="${WORK}/data"
CONFIRM="${WORK}/runs/pinn_confirmatory"
SHUFFLE="${WORK}/runs/pinn_shuffle_control"
LOG="${WORK}/logs/job_${SLURM_JOB_ID}"
SCRIPT="${WORK}/scripts/run_pinn_confirmatory.py"

mkdir -p "${LOG}" "${CONFIRM}" "${SHUFFLE}"

###############################################################################
# Environment
###############################################################################
module purge
module load cuda/12.4
source "${VENV}/bin/activate"

export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "============================================================"
echo "PINN Full Factorial — NANO5 Job ${SLURM_JOB_ID}"
echo "============================================================"
echo "Date:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "Node:    ${SLURMD_NODENAME}"
echo "Python:  $(python3 --version 2>&1)"
echo "PyTorch: $(python3 -c 'import torch; print(torch.__version__)' 2>&1)"
echo "GPUs:    $(python3 -c 'import torch; print(torch.cuda.device_count())' 2>&1)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null
echo "============================================================"

# Verify 8 GPUs
GPU_COUNT=$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)
if [ "${GPU_COUNT}" -lt 8 ]; then
    echo "ERROR: Expected 8 GPUs, got ${GPU_COUNT}. Aborting."
    exit 1
fi

# Verify data
MISSING=0
for s in V1_02 V1_03 V2_01 V2_02 V2_03; do
    [ -f "${DATA}/euroc_${s}.npz" ] || { echo "MISSING: euroc_${s}.npz"; MISSING=1; }
done
for r in room1 room2 room3 room4 room5 room6; do
    [ -f "${DATA}/tumvi_${r}.npz" ] || { echo "MISSING: tumvi_${r}.npz"; MISSING=1; }
done
[ "${MISSING}" -eq 1 ] && exit 1
echo "Data check: OK (11 npz files)"
echo ""

###############################################################################
# Signal handling
###############################################################################
PIDS=()
cleanup() {
    echo "[$(date '+%H:%M:%S')] Signal received, stopping all workers..."
    for pid in "${PIDS[@]}"; do
        kill -TERM "$pid" 2>/dev/null
    done
    sleep 15
    for pid in "${PIDS[@]}"; do
        kill -9 "$pid" 2>/dev/null
    done
    echo "Confirmatory: $(find ${CONFIRM} -name cv_report.json 2>/dev/null | wc -l)/150"
    echo "Shuffle ctrl: $(find ${SHUFFLE} -name cv_report.json 2>/dev/null | wc -l)/30"
    exit 0
}
trap cleanup SIGTERM SIGINT SIGHUP

###############################################################################
# GPU Worker Function
###############################################################################
# Each GPU runs Phase 1 (confirmatory) then Phase 2 (shuffle control)
# for its assigned model×dataset combo.
#
# Allocation (balanced by model speed):
#   GPU 0: LSTM × EuRoC     (25 confirm + 5 shuffle = 30)
#   GPU 1: LSTM × TUM-VI    (25 confirm + 5 shuffle = 30)
#   GPU 2: TCN × EuRoC      (25 confirm + 5 shuffle = 30)
#   GPU 3: TCN × TUM-VI     (25 confirm + 5 shuffle = 30)
#   GPU 4: Transformer × EuRoC seeds 42,123,314     (15 confirm + 3 shuffle = 18)
#   GPU 5: Transformer × EuRoC seeds 2024,31415     (10 confirm + 2 shuffle = 12)
#   GPU 6: Transformer × TUM-VI seeds 42,123,314    (15 confirm + 3 shuffle = 18)
#   GPU 7: Transformer × TUM-VI seeds 2024,31415    (10 confirm + 2 shuffle = 12)
#
# Total: 30+30+30+30+18+12+18+12 = 180 ✓
###############################################################################

RUN="python3 ${SCRIPT} --machine nano5 --data-dir ${DATA}"

echo "[$(date '+%H:%M:%S')] Launching 8 GPU workers (3 parallel/GPU, batch=8192)..."
echo ""

# GPU 0: LSTM × EuRoC (30 exp)
(
    CUDA_VISIBLE_DEVICES=0 ${RUN} --output-dir ${CONFIRM} --model lstm --dataset euroc
    CUDA_VISIBLE_DEVICES=0 ${RUN} --output-dir ${SHUFFLE} --model lstm --dataset euroc --lambda 0 --no-shuffle
) >> "${LOG}/gpu0_lstm_euroc.log" 2>&1 &
PIDS+=($!)
echo "  GPU 0: LSTM×EuRoC (30 exp, PID $!)"

# GPU 1: LSTM × TUM-VI (30 exp)
(
    CUDA_VISIBLE_DEVICES=1 ${RUN} --output-dir ${CONFIRM} --model lstm --dataset tumvi
    CUDA_VISIBLE_DEVICES=1 ${RUN} --output-dir ${SHUFFLE} --model lstm --dataset tumvi --lambda 0 --no-shuffle
) >> "${LOG}/gpu1_lstm_tumvi.log" 2>&1 &
PIDS+=($!)
echo "  GPU 1: LSTM×TUM-VI (30 exp, PID $!)"

# GPU 2: TCN × EuRoC (30 exp)
(
    CUDA_VISIBLE_DEVICES=2 ${RUN} --output-dir ${CONFIRM} --model tcn --dataset euroc
    CUDA_VISIBLE_DEVICES=2 ${RUN} --output-dir ${SHUFFLE} --model tcn --dataset euroc --lambda 0 --no-shuffle
) >> "${LOG}/gpu2_tcn_euroc.log" 2>&1 &
PIDS+=($!)
echo "  GPU 2: TCN×EuRoC (30 exp, PID $!)"

# GPU 3: TCN × TUM-VI (30 exp)
(
    CUDA_VISIBLE_DEVICES=3 ${RUN} --output-dir ${CONFIRM} --model tcn --dataset tumvi
    CUDA_VISIBLE_DEVICES=3 ${RUN} --output-dir ${SHUFFLE} --model tcn --dataset tumvi --lambda 0 --no-shuffle
) >> "${LOG}/gpu3_tcn_tumvi.log" 2>&1 &
PIDS+=($!)
echo "  GPU 3: TCN×TUM-VI (30 exp, PID $!)"

# GPU 4: Transformer × EuRoC seeds 42,123,314 (18 exp)
(
    CUDA_VISIBLE_DEVICES=4 ${RUN} --output-dir ${CONFIRM} --model transformer --dataset euroc --seeds "42,123,314"
    CUDA_VISIBLE_DEVICES=4 ${RUN} --output-dir ${SHUFFLE} --model transformer --dataset euroc --lambda 0 --no-shuffle --seeds "42,123,314"
) >> "${LOG}/gpu4_trans_euroc_a.log" 2>&1 &
PIDS+=($!)
echo "  GPU 4: Transformer×EuRoC s42,123,314 (18 exp, PID $!)"

# GPU 5: Transformer × EuRoC seeds 2024,31415 (12 exp)
(
    CUDA_VISIBLE_DEVICES=5 ${RUN} --output-dir ${CONFIRM} --model transformer --dataset euroc --seeds "2024,31415"
    CUDA_VISIBLE_DEVICES=5 ${RUN} --output-dir ${SHUFFLE} --model transformer --dataset euroc --lambda 0 --no-shuffle --seeds "2024,31415"
) >> "${LOG}/gpu5_trans_euroc_b.log" 2>&1 &
PIDS+=($!)
echo "  GPU 5: Transformer×EuRoC s2024,31415 (12 exp, PID $!)"

# GPU 6: Transformer × TUM-VI seeds 42,123,314 (18 exp)
(
    CUDA_VISIBLE_DEVICES=6 ${RUN} --output-dir ${CONFIRM} --model transformer --dataset tumvi --seeds "42,123,314"
    CUDA_VISIBLE_DEVICES=6 ${RUN} --output-dir ${SHUFFLE} --model transformer --dataset tumvi --lambda 0 --no-shuffle --seeds "42,123,314"
) >> "${LOG}/gpu6_trans_tumvi_a.log" 2>&1 &
PIDS+=($!)
echo "  GPU 6: Transformer×TUM-VI s42,123,314 (18 exp, PID $!)"

# GPU 7: Transformer × TUM-VI seeds 2024,31415 (12 exp)
(
    CUDA_VISIBLE_DEVICES=7 ${RUN} --output-dir ${CONFIRM} --model transformer --dataset tumvi --seeds "2024,31415"
    CUDA_VISIBLE_DEVICES=7 ${RUN} --output-dir ${SHUFFLE} --model transformer --dataset tumvi --lambda 0 --no-shuffle --seeds "2024,31415"
) >> "${LOG}/gpu7_trans_tumvi_b.log" 2>&1 &
PIDS+=($!)
echo "  GPU 7: Transformer×TUM-VI s2024,31415 (12 exp, PID $!)"

echo ""
echo "[$(date '+%H:%M:%S')] All workers launched. PIDs: ${PIDS[*]}"
echo ""

###############################################################################
# Wait + progress monitoring
###############################################################################
FAIL=0
DONE=0
for pid in "${PIDS[@]}"; do
    wait "$pid"
    rc=$?
    DONE=$((DONE + 1))
    if [ $rc -ne 0 ]; then
        FAIL=$((FAIL + 1))
        echo "[$(date '+%H:%M:%S')] GPU worker PID ${pid} FAILED (rc=${rc}) [${DONE}/8]"
    else
        echo "[$(date '+%H:%M:%S')] GPU worker PID ${pid} OK [${DONE}/8]"
    fi
    # Progress snapshot
    C=$(find ${CONFIRM} -name cv_report.json 2>/dev/null | wc -l)
    S=$(find ${SHUFFLE} -name cv_report.json 2>/dev/null | wc -l)
    echo "  Progress: confirmatory ${C}/150, shuffle ${S}/30"
done

###############################################################################
# Final report
###############################################################################
echo ""
echo "============================================================"
echo "FINAL REPORT — Job ${SLURM_JOB_ID}"
echo "============================================================"
echo "Completed: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Workers:   $((8 - FAIL))/8 OK, ${FAIL} failed"
echo ""

C_TOTAL=$(find ${CONFIRM} -name cv_report.json 2>/dev/null | wc -l)
S_TOTAL=$(find ${SHUFFLE} -name cv_report.json 2>/dev/null | wc -l)
echo "Confirmatory: ${C_TOTAL}/150"
echo "Shuffle ctrl: ${S_TOTAL}/30"
echo "TOTAL:        $((C_TOTAL + S_TOTAL))/180"
echo ""

for m in lstm tcn transformer; do
    for d in euroc tumvi; do
        cc=$(find ${CONFIRM} -name cv_report.json -path "*/${m}_${d}_*" 2>/dev/null | wc -l)
        sc=$(find ${SHUFFLE} -name cv_report.json -path "*/${m}_${d}_*" 2>/dev/null | wc -l)
        echo "  ${m}×${d}: confirm=${cc}/25 shuffle=${sc}/5"
    done
done

echo ""
echo "Results: ${CONFIRM} + ${SHUFFLE}"
echo "Logs:    ${LOG}"
echo "============================================================"

exit ${FAIL}
