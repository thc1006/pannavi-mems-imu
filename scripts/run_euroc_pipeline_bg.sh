#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DOWNLOAD_DIR="data/euroc_raw_downloads"
RAW_DIR="data/euroc_raw"
mkdir -p "${DOWNLOAD_DIR}" "${RAW_DIR}"

# Required CUDA runtime libs for torch+cu121 from uv environment
NVIDIA_LIBS="$(find .venv/lib/python3.12/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: -)"
if [[ -n "${NVIDIA_LIBS}" ]]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${LD_LIBRARY_PATH:-}"
fi

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export UV_NO_SYNC=1

download_bitstream() {
  local name="$1"
  local uuid="$2"
  local outfile="$3"
  local min_bytes="$4"
  local url="https://www.research-collection.ethz.ch/server/api/core/bitstreams/${uuid}/content"

  mkdir -p "$(dirname "${outfile}")"

  if [[ -f "${outfile}" ]]; then
    local existing_size
    existing_size="$(stat -c%s "${outfile}")"
    if (( existing_size >= min_bytes )); then
      echo "[download] ${name}: already present (${existing_size} bytes), skip"
      return
    fi
    if (( existing_size < 1048576 )); then
      echo "[download] ${name}: removing tiny invalid file (${existing_size} bytes)"
      rm -f "${outfile}"
    fi
  fi

  echo "[download] ${name}: start/resume from ${url}"
  curl -fL --retry 12 --retry-delay 10 --retry-all-errors \
    -C - -o "${outfile}" "${url}"

  local final_size
  final_size="$(stat -c%s "${outfile}")"
  if (( final_size < min_bytes )); then
    echo "[download] ${name}: size too small (${final_size} < ${min_bytes})" >&2
    return 1
  fi

  echo "[download] ${name}: completed (${final_size} bytes)"
}

extract_zip() {
  local zipfile="$1"
  echo "[extract] ${zipfile} -> ${RAW_DIR}"
  unzip -q -o "${zipfile}" -d "${RAW_DIR}"
}

link_sequence() {
  local seq_name="$1"
  local target_path
  target_path="$(find "${RAW_DIR}" -type d -name "${seq_name}" | head -n 1 || true)"
  if [[ -z "${target_path}" ]]; then
    echo "[link] sequence not found: ${seq_name}" >&2
    return 1
  fi

  local link_path="${RAW_DIR}/${seq_name}"
  # Use an absolute path to avoid creating broken nested relative links.
  target_path="$(realpath "${target_path}")"
  ln -sfn "${target_path}" "${link_path}"
  echo "[link] ${link_path} -> ${target_path}"
}

convert_sequence() {
  local seq_name="$1"
  local short_name="$2"
  local out_npz="data/euroc_${short_name}.npz"
  echo "[convert] ${seq_name} -> ${out_npz}"
  uv run python scripts/convert_euroc.py --sequence "${RAW_DIR}/${seq_name}" --output "${out_npz}"
}

extract_inner_sequence_zip() {
  local seq_name="$1"
  local seq_dir="${RAW_DIR}/${seq_name}"
  local inner_zip="${seq_dir}/${seq_name}.zip"
  if [[ -f "${inner_zip}" ]]; then
    echo "[extract-inner] ${inner_zip} -> ${seq_dir}"
    unzip -q -o "${inner_zip}" -d "${seq_dir}"
  fi
}

echo "=== EuRoC pipeline started at $(date -Is) ==="

download_bitstream "vicon_room1" "02ecda9a-298f-498b-970c-b7c44334d880" "${DOWNLOAD_DIR}/vicon_room1.zip" 5000000000
download_bitstream "vicon_room2" "ea12bc01-3677-4b4c-853d-87c7870b8c44" "${DOWNLOAD_DIR}/vicon_room2.zip" 5000000000

extract_zip "${DOWNLOAD_DIR}/vicon_room1.zip"
extract_zip "${DOWNLOAD_DIR}/vicon_room2.zip"

for seq in V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult; do
  link_sequence "${seq}"
  extract_inner_sequence_zip "${seq}"
done

convert_sequence "V1_02_medium" "V1_02"
convert_sequence "V1_03_difficult" "V1_03"
convert_sequence "V2_01_easy" "V2_01"
convert_sequence "V2_02_medium" "V2_02"
convert_sequence "V2_03_difficult" "V2_03"

echo "[manifest] rebuilding data/dataset_manifest.json"
uv run python - <<'PY'
from pathlib import Path
from mems_ai_calibration.registry import scan_datasets, write_registry
entries = scan_datasets(Path("data"))
write_registry(entries, Path("data/dataset_manifest.json"))
print(f"datasets={len(entries)}")
PY

RUN_ID="$(date -u +%Y%m%d_%H%M)_cv_euroc_lstm_maxperf"
OUTDIR="runs/${RUN_ID}"
mkdir -p "${OUTDIR}"

echo "[train] start EuRoC LOSO in ${OUTDIR}"
stdbuf -oL -eL uv run python -u scripts/cross_validate_euroc.py \
  --config configs/euroc_lstm_rtx3090_maxperf.yaml \
  --data-dir data \
  --outdir "${OUTDIR}" 2>&1 | tee "${OUTDIR}/run.log"

RC=${PIPESTATUS[0]}
echo "[train] exit_code=${RC}"
echo "=== EuRoC pipeline finished at $(date -Is) ==="
exit "${RC}"
