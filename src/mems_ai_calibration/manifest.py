"""Manifest generation for reproducible training runs.

This module provides utilities to collect all metadata needed to reproduce
a training run, including git state, hardware info, data checksums, and results.
"""

import copy
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch


def generate_run_id(
    model_name: str = "mlp", dataset_tag: str = "synthetic"
) -> str:
    """Generate a run ID like '20260206_2205_mlp_synthetic'.

    Args:
        model_name: Name of the model architecture (e.g., "mlp", "lstm")
        dataset_tag: Dataset identifier (e.g., "synthetic", "tumvi", "euroc")

    Returns:
        Run ID string in format YYYYMMDD_HHMM_{model}_{dataset}
    """
    now = datetime.now(tz=timezone.utc)
    date_str = now.strftime("%Y%m%d")
    time_str = now.strftime("%H%M")
    return f"{date_str}_{time_str}_{model_name}_{dataset_tag}"


def _get_git_sha() -> str:
    """Get short git commit SHA.

    Returns:
        7-char short SHA, or "unknown" if not in a git repo
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def _get_git_dirty() -> bool:
    """Check if git working directory is dirty.

    Returns:
        True if there are uncommitted changes, False otherwise
    """
    try:
        result = subprocess.run(
            ["git", "diff", "--quiet"],
            capture_output=True,
            timeout=5,
        )
        # Exit code 0 = clean, 1 = dirty
        return result.returncode != 0
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return False


def _compute_file_sha256(filepath: Path, prefix_len: int = 16) -> str:
    """Compute SHA-256 hash of a file.

    Args:
        filepath: Path to file to hash
        prefix_len: Number of hex chars to return (default 16)

    Returns:
        First prefix_len characters of hex digest
    """
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        # Read in chunks for large files
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()[:prefix_len]


def _get_hardware_info() -> dict:
    """Collect hardware information.

    Returns:
        Dict with device, cuda_version, torch_version
    """
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "cpu"

    return {
        "device": device_name,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }


def build_manifest(
    run_id: str,
    seed: int,
    config: dict,
    data_path: str | Path,
    train_report: dict,
    eval_metrics: dict | None = None,
) -> dict:
    """Build a manifest dict with all metadata for a training run.

    Args:
        run_id: Unique identifier for this run
        seed: Random seed used
        config: Full YAML config as a dict
        data_path: Path to the data file (e.g., NPZ)
        train_report: Training results dict (best_val_mse, train_size, etc.)
        eval_metrics: Optional evaluation metrics dict (from evaluate_drift)

    Returns:
        Manifest dict with all metadata
    """
    data_path = Path(data_path)

    # Merge results
    results = {}
    results.update(train_report)
    if eval_metrics is not None:
        results.update(eval_metrics)

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "git_sha": _get_git_sha(),
        "git_dirty": _get_git_dirty(),
        "seed": seed,
        "hardware": _get_hardware_info(),
        "data": {
            "path": str(data_path),
            "sha256": _compute_file_sha256(data_path),
        },
        "config": copy.deepcopy(config),
        "results": results,
    }

    return manifest


def write_manifest(manifest: dict, outdir: str | Path) -> Path:
    """Write manifest.json to outdir.

    Args:
        manifest: Manifest dict from build_manifest()
        outdir: Output directory path

    Returns:
        Path to the written manifest.json file
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    manifest_path = outdir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path
