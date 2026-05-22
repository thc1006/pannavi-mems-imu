#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <config.yaml> <outdir> [--rooms room1 room2 ...]"
  exit 1
fi

CONFIG_PATH="$1"
OUTDIR="$2"
shift 2

ROOM_ARGS=("$@")
mkdir -p "${OUTDIR}"

CPU_CORES="$(nproc)"
if [[ "${CPU_CORES}" -gt 4 ]]; then
  NUM_WORKERS=$((CPU_CORES - 2))
else
  NUM_WORKERS=2
fi

PATCHED_CONFIG="${OUTDIR}/_maxperf_config.yaml"

UV_NO_SYNC=1 uv run python - "${CONFIG_PATH}" "${PATCHED_CONFIG}" "${NUM_WORKERS}" <<'PY'
from __future__ import annotations

import sys
from pathlib import Path

import yaml

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
num_workers = int(sys.argv[3])

cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
train = cfg.setdefault("train", {})

train["device"] = "cuda"
train["num_workers"] = num_workers
train["pin_memory"] = True
train["prefetch_factor"] = 4
train["persistent_workers"] = True
train["use_tf32"] = True
train["matmul_precision"] = "high"
train["cudnn_benchmark"] = True

dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"Wrote {dst}")
PY

LOG_PATH="${OUTDIR}/run.log"
echo "Using workers=${NUM_WORKERS}, log=${LOG_PATH}"

set +e
PYTHONUNBUFFERED=1 \
PYTHONFAULTHANDLER=1 \
CUDA_LAUNCH_BLOCKING=0 \
UV_NO_SYNC=1 \
stdbuf -oL -eL \
uv run python -u scripts/cross_validate_tumvi.py \
  --config "${PATCHED_CONFIG}" \
  --outdir "${OUTDIR}" \
  "${ROOM_ARGS[@]}" 2>&1 | tee "${LOG_PATH}"
RC=${PIPESTATUS[0]}
set -e
echo "__PY_EXIT__=${RC}" | tee -a "${LOG_PATH}"
exit "${RC}"
