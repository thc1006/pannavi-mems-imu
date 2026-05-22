#!/usr/bin/env bash
set -euo pipefail

BASE_CONFIG="${1:-configs/tumvi_tcn_gtsam.yaml}"
shift $(( $# > 0 ? 1 : 0 ))

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-runs/cv_tumvi_tcn_guardrail_ablation_${TS}}"
mkdir -p "${OUT_ROOT}"

UV_NO_SYNC=1 uv run python - "${BASE_CONFIG}" "${OUT_ROOT}" <<'PY'
from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

base_path = Path(sys.argv[1])
out_root = Path(sys.argv[2])
cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
train = cfg.setdefault("train", {})

variants = {
    "no_guard": {"enable_ood_gate": False, "enable_low_drift_fallback": False},
    "fallback_only": {"enable_ood_gate": False, "enable_low_drift_fallback": True},
    "ood_only": {"enable_ood_gate": True, "enable_low_drift_fallback": False},
    "full_guard": {"enable_ood_gate": True, "enable_low_drift_fallback": True},
}

for name, flags in variants.items():
    c = copy.deepcopy(cfg)
    t = c.setdefault("train", {})
    t["enable_ood_gate"] = flags["enable_ood_gate"]
    t["enable_low_drift_fallback"] = flags["enable_low_drift_fallback"]
    out_path = out_root / f"config_{name}.yaml"
    out_path.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    print(f"Wrote {out_path}")
PY

for variant in no_guard fallback_only ood_only full_guard; do
  variant_config="${OUT_ROOT}/config_${variant}.yaml"
  variant_outdir="${OUT_ROOT}/${variant}"
  echo "=== Running variant: ${variant} ==="
  scripts/run_tumvi_cv_maxperf.sh "${variant_config}" "${variant_outdir}" "$@"
done

echo "Ablation completed: ${OUT_ROOT}"
