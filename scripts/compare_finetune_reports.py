#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mems_ai_calibration.reporting import compare_finetune_reports


def _load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare finetune reports")
    parser.add_argument("--base", required=True, help="Path to baseline finetune_report.json")
    parser.add_argument("--candidate", required=True, help="Path to candidate finetune_report.json")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    base_report = _load_report(Path(args.base))
    candidate_report = _load_report(Path(args.candidate))
    payload = compare_finetune_reports(base_report, candidate_report)

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved comparison to {out_path}")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
