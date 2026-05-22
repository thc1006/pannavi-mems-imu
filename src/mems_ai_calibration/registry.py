"""Dataset registry for tracking .npz datasets with metadata."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class DatasetEntry:
    """Metadata entry for a single .npz dataset."""

    name: str  # e.g. "tumvi_room1", "demo_imu"
    path: str  # relative path from project root
    source: str  # "synthetic" | "tumvi" | "euroc" | "custom"
    sha256: str  # first 16 hex chars of file sha256
    n_samples: int
    duration_s: float
    dt_s: float  # median timestep
    has_bias_true: bool  # True if bias_true is non-zero
    created_at: str  # ISO timestamp


def _compute_sha256(path: Path) -> str:
    """Compute SHA256 hash of file, return first 16 hex chars."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _infer_source(name: str, path: Path) -> str:
    """Infer dataset source from name or path."""
    name_lower = name.lower()
    path_lower = str(path).lower()

    if "tumvi" in name_lower or "tumvi" in path_lower:
        return "tumvi"
    elif "euroc" in name_lower or "euroc" in path_lower:
        return "euroc"
    elif "synthetic" in name_lower or "demo" in name_lower:
        return "synthetic"
    else:
        return "custom"


def compute_dataset_entry(path: Path, name: str | None = None) -> DatasetEntry:
    """Compute dataset entry from .npz file.

    Args:
        path: Path to .npz file
        name: Optional name override (default: stem of filename)

    Returns:
        DatasetEntry with all fields computed
    """
    if not path.exists():
        msg = f"Dataset file not found: {path}"
        raise FileNotFoundError(msg)

    # Load dataset
    d = np.load(str(path))
    required_keys = {"t", "omega_true", "omega_meas", "acc_true", "temp", "quat_true", "bias_true"}
    missing = required_keys - set(d.keys())
    if missing:
        msg = f"Missing required keys in {path}: {missing}"
        raise ValueError(msg)

    t = d["t"]
    bias_true = d["bias_true"]

    # Compute metadata
    entry_name = name if name is not None else path.stem
    n_samples = len(t)
    duration_s = float(t[-1] - t[0]) if n_samples > 1 else 0.0

    # Compute median timestep
    if n_samples > 1:
        dt_s = float(np.median(np.diff(t)))
    else:
        dt_s = 0.0

    # Check if bias_true is non-zero
    has_bias_true = bool(np.any(np.abs(bias_true) > 1e-8))

    # Compute SHA256
    sha256 = _compute_sha256(path)

    # Infer source
    source = _infer_source(entry_name, path)

    # Created timestamp (file mtime)
    created_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()

    return DatasetEntry(
        name=entry_name,
        path=str(path),
        source=source,
        sha256=sha256,
        n_samples=n_samples,
        duration_s=duration_s,
        dt_s=dt_s,
        has_bias_true=has_bias_true,
        created_at=created_at,
    )


def scan_datasets(data_dir: Path = Path("data")) -> list[DatasetEntry]:
    """Scan directory for .npz files and compute entries.

    Args:
        data_dir: Directory to scan (default: "data")

    Returns:
        Sorted list of DatasetEntry objects
    """
    if not data_dir.exists():
        return []

    entries = []
    for npz_path in sorted(data_dir.glob("*.npz")):
        try:
            entry = compute_dataset_entry(npz_path)
            entries.append(entry)
        except (FileNotFoundError, ValueError) as e:
            # Skip files that don't conform to contract
            print(f"Warning: Skipping {npz_path}: {e}")
            continue

    return sorted(entries, key=lambda e: e.name)


def write_registry(
    entries: list[DatasetEntry], path: Path = Path("dataset_manifest.json")
) -> None:
    """Write dataset registry to JSON file.

    Args:
        entries: List of DatasetEntry objects
        path: Output path (default: "dataset_manifest.json")
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": [asdict(e) for e in entries],
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_registry(path: Path = Path("dataset_manifest.json")) -> list[DatasetEntry]:
    """Load dataset registry from JSON file.

    Args:
        path: Input path (default: "dataset_manifest.json")

    Returns:
        List of DatasetEntry objects
    """
    if not path.exists():
        msg = f"Registry file not found: {path}"
        raise FileNotFoundError(msg)

    with open(path) as f:
        data = json.load(f)

    return [DatasetEntry(**e) for e in data["datasets"]]
