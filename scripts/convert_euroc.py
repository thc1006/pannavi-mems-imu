#!/usr/bin/env python3
"""Convert EuRoC MAV sequences to NpzDataset format.

Usage:
    # Single sequence
    uv run python scripts/convert_euroc.py \
        --sequence data/euroc_raw/V1_02_medium \
        --output data/euroc_V1_02.npz

    # With pseudo-bias instead of GT bias
    uv run python scripts/convert_euroc.py \
        --sequence data/euroc_raw/V1_02_medium \
        --output data/euroc_V1_02_pseudo.npz \
        --no-gt-bias

    # All Vicon sequences
    for seq in V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult; do
        uv run python scripts/convert_euroc.py \
            --sequence data/euroc_raw/$seq \
            --output data/euroc_${seq}.npz
    done
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from mems_ai_calibration.converters.euroc import convert_euroc_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert EuRoC MAV to NpzDataset")
    parser.add_argument("--sequence", required=True, help="Path to EuRoC sequence directory")
    parser.add_argument("--output", required=True, help="Output .npz file path")
    parser.add_argument(
        "--no-gt-bias", action="store_true",
        help="Use pseudo-bias (omega_meas - omega_true) instead of GT bias",
    )
    args = parser.parse_args()

    seq_dir = Path(args.sequence)
    if not seq_dir.exists():
        print(f"ERROR: Sequence directory not found: {seq_dir}")
        sys.exit(1)

    print(f"Converting {seq_dir.name}...")
    ds = convert_euroc_sequence(seq_dir, use_gt_bias=not args.no_gt_bias)

    duration = ds.t[-1] - ds.t[0]
    print(f"  Samples: {len(ds.t)}")
    print(f"  Duration: {duration:.1f}s")
    print(f"  dt: {ds.t[1] - ds.t[0]:.4f}s ({1 / (ds.t[1] - ds.t[0]):.0f} Hz)")

    # Bias statistics
    bias_std = np.std(ds.bias_true)
    bias_mean = np.mean(np.abs(ds.bias_true))
    print(f"  Bias std: {bias_std:.6f} rad/s")
    print(f"  Bias |mean|: {bias_mean:.6f} rad/s")
    print(f"  Bias type: {'GT' if not args.no_gt_bias else 'pseudo'}")

    ds.save(args.output)
    print(f"  Saved to {args.output}")


if __name__ == "__main__":
    main()
