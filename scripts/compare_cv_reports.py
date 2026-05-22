#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mems_ai_calibration.reporting import compare_cv_reports, decide_huber_default


def _load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two CV reports")
    parser.add_argument("--base", required=True, help="Path to baseline cv_report.json")
    parser.add_argument("--candidate", required=True, help="Path to candidate cv_report.json")
    parser.add_argument("--exclude-rooms", nargs="*", default=None, help="Rooms to exclude from summary")
    parser.add_argument("--room1-max-increase", type=float, default=0.0)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    base_report = _load_report(Path(args.base))
    candidate_report = _load_report(Path(args.candidate))

    comparison = compare_cv_reports(
        base_report, candidate_report, exclude_rooms=args.exclude_rooms
    )
    decision = decide_huber_default(
        base_report, candidate_report, room1_max_increase=args.room1_max_increase
    )
    payload = {"comparison": comparison, "huber_decision": decision}

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved comparison to {out_path}")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
