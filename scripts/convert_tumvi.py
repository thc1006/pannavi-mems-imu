#!/usr/bin/env python3
"""Convert TUM-VI dataset sequences to NpzDataset format.

Usage:
    uv run python scripts/convert_tumvi.py \
        --sequence room1 \
        --tumvi-dir data/tumvi_raw/ \
        --out data/tumvi_room1.npz

TUM-VI Dataset Structure:
    dataset-room1_512_16/
    └── mav0/
        ├── imu0/
        │   └── data.csv
        └── mocap0/
            └── data.csv

Download from:
    https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset
    or
    https://github.com/BahMoh/TUMVI-IMU-only-Dataset-room1-to-room6
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from mems_ai_calibration.converters.tumvi import convert_tumvi_sequence

console = Console()


def find_tumvi_sequence(tumvi_dir: Path, sequence: str) -> tuple[Path, Path] | None:
    """Find IMU and MoCap CSV files for a TUM-VI sequence.

    Args:
        tumvi_dir: Base directory containing TUM-VI data
        sequence: Sequence name (e.g., "room1", "room2")

    Returns:
        (imu_csv, mocap_csv) paths if found, else None
    """
    # Try common naming patterns
    patterns = [
        f"dataset-{sequence}_512_16",
        f"dataset-{sequence}",
        f"{sequence}_512_16",
        sequence,
    ]

    for pattern in patterns:
        seq_dir = tumvi_dir / pattern / "mav0"
        if seq_dir.exists():
            imu_csv = seq_dir / "imu0" / "data.csv"
            mocap_csv = seq_dir / "mocap0" / "data.csv"
            if imu_csv.exists() and mocap_csv.exists():
                return imu_csv, mocap_csv

    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert TUM-VI sequences to NpzDataset format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--sequence",
        type=str,
        required=True,
        help='Sequence name (e.g., "room1", "room2", ..., "room6")',
    )
    parser.add_argument(
        "--tumvi-dir",
        type=Path,
        default=Path("data/tumvi_raw"),
        help="Directory containing raw TUM-VI data (default: data/tumvi_raw/)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output NPZ path (e.g., data/tumvi_room1.npz)",
    )
    parser.add_argument(
        "--savgol-window",
        type=int,
        default=31,
        help="Savitzky-Golay window length for omega computation (default: 31)",
    )
    parser.add_argument(
        "--savgol-order",
        type=int,
        default=3,
        help="Savitzky-Golay polynomial order (default: 3)",
    )

    args = parser.parse_args()

    # Check if TUM-VI directory exists
    if not args.tumvi_dir.exists():
        console.print(
            f"[red]Error:[/red] TUM-VI directory not found: {args.tumvi_dir}", style="bold"
        )
        console.print("\n[yellow]Please download TUM-VI dataset from:[/yellow]")
        console.print("  https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset")
        console.print("  or")
        console.print("  https://github.com/BahMoh/TUMVI-IMU-only-Dataset-room1-to-room6")
        console.print(
            f"\n[yellow]Extract the data to:[/yellow] {args.tumvi_dir.absolute()}"
        )
        return

    # Find sequence files
    console.print(
        f"[cyan]Searching for sequence '{args.sequence}' in {args.tumvi_dir}...[/cyan]"
    )
    result = find_tumvi_sequence(args.tumvi_dir, args.sequence)
    if result is None:
        console.print(
            f"[red]Error:[/red] Could not find sequence '{args.sequence}' in {args.tumvi_dir}",
            style="bold",
        )
        console.print("\n[yellow]Expected directory structure:[/yellow]")
        console.print(f"  {args.tumvi_dir}/dataset-{args.sequence}_512_16/mav0/imu0/data.csv")
        console.print(
            f"  {args.tumvi_dir}/dataset-{args.sequence}_512_16/mav0/mocap0/data.csv"
        )
        return

    imu_csv, mocap_csv = result
    console.print(f"[green]✓[/green] Found IMU data: {imu_csv}")
    console.print(f"[green]✓[/green] Found MoCap data: {mocap_csv}")

    # Convert
    console.print("\n[cyan]Converting sequence with:[/cyan]")
    console.print(f"  Savitzky-Golay window: {args.savgol_window}")
    console.print(f"  Polynomial order: {args.savgol_order}")

    dataset = convert_tumvi_sequence(
        imu_csv=imu_csv,
        mocap_csv=mocap_csv,
        savgol_window=args.savgol_window,
        savgol_order=args.savgol_order,
    )

    # Save
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.save(args.out)

    console.print("\n[green]✓ Conversion complete![/green]")
    console.print(f"  Output: {args.out.absolute()}")
    console.print(f"  Duration: {dataset.t[-1] - dataset.t[0]:.2f} seconds")
    console.print(f"  Samples: {len(dataset.t)}")
    console.print(f"  IMU rate: {len(dataset.t) / (dataset.t[-1] - dataset.t[0]):.1f} Hz")


if __name__ == "__main__":
    main()
