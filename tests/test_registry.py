"""Tests for dataset registry module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.registry import (
    compute_dataset_entry,
    load_registry,
    scan_datasets,
    write_registry,
)


@pytest.fixture
def temp_data_dir(tmp_path: Path) -> Path:
    """Create temporary data directory."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def synthetic_dataset(temp_data_dir: Path) -> Path:
    """Create a synthetic .npz dataset for testing."""
    n = 1000
    t = np.linspace(0, 10, n)
    omega_true = np.random.randn(n, 3) * 0.1
    omega_meas = omega_true + np.random.randn(n, 3) * 0.01
    acc_true = np.random.randn(n, 3) * 0.5
    temp = 25.0 + np.random.randn(n) * 2.0
    quat_true = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    bias_true = np.random.randn(n, 3) * 0.001

    ds = NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=acc_true,
        temp=temp,
        quat_true=quat_true,
        bias_true=bias_true,
    )

    path = temp_data_dir / "test_synthetic.npz"
    ds.save(path)
    return path


@pytest.fixture
def zero_bias_dataset(temp_data_dir: Path) -> Path:
    """Create a dataset with zero bias_true."""
    n = 500
    t = np.linspace(0, 5, n)
    omega_true = np.random.randn(n, 3) * 0.1
    omega_meas = omega_true + np.random.randn(n, 3) * 0.01
    acc_true = np.random.randn(n, 3) * 0.5
    temp = 25.0 + np.random.randn(n) * 2.0
    quat_true = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    bias_true = np.zeros((n, 3))

    ds = NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=acc_true,
        temp=temp,
        quat_true=quat_true,
        bias_true=bias_true,
    )

    path = temp_data_dir / "test_zero_bias.npz"
    ds.save(path)
    return path


def test_compute_dataset_entry_basic(synthetic_dataset: Path) -> None:
    """Test compute_dataset_entry produces correct fields."""
    entry = compute_dataset_entry(synthetic_dataset)

    assert entry.name == "test_synthetic"
    assert entry.path == str(synthetic_dataset)
    assert entry.source == "synthetic"
    assert entry.n_samples == 1000
    assert 9.9 < entry.duration_s < 10.1  # ~10 seconds
    assert 0.009 < entry.dt_s < 0.011  # ~0.01 seconds median timestep
    assert entry.has_bias_true is True
    assert len(entry.sha256) == 16  # first 16 hex chars
    assert entry.created_at.endswith("Z") or "+" in entry.created_at  # ISO format with timezone


def test_compute_dataset_entry_sha256_deterministic(synthetic_dataset: Path) -> None:
    """Test SHA256 is deterministic for same file."""
    entry1 = compute_dataset_entry(synthetic_dataset)
    entry2 = compute_dataset_entry(synthetic_dataset)

    assert entry1.sha256 == entry2.sha256


def test_compute_dataset_entry_source_inference(temp_data_dir: Path) -> None:
    """Test source inference from filename."""
    # Create test datasets with different names
    n = 100
    t = np.linspace(0, 1, n)
    ds = NpzDataset(
        t=t,
        omega_true=np.zeros((n, 3)),
        omega_meas=np.zeros((n, 3)),
        acc_true=np.zeros((n, 3)),
        temp=np.full(n, 25.0),
        quat_true=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        bias_true=np.zeros((n, 3)),
    )

    # TUM-VI dataset
    tumvi_path = temp_data_dir / "tumvi_room1.npz"
    ds.save(tumvi_path)
    entry = compute_dataset_entry(tumvi_path)
    assert entry.source == "tumvi"

    # EuRoC dataset
    euroc_path = temp_data_dir / "euroc_MH_01.npz"
    ds.save(euroc_path)
    entry = compute_dataset_entry(euroc_path)
    assert entry.source == "euroc"

    # Synthetic dataset
    synth_path = temp_data_dir / "synthetic_v001.npz"
    ds.save(synth_path)
    entry = compute_dataset_entry(synth_path)
    assert entry.source == "synthetic"

    # Demo dataset
    demo_path = temp_data_dir / "demo_imu.npz"
    ds.save(demo_path)
    entry = compute_dataset_entry(demo_path)
    assert entry.source == "synthetic"

    # Custom dataset
    custom_path = temp_data_dir / "my_custom_data.npz"
    ds.save(custom_path)
    entry = compute_dataset_entry(custom_path)
    assert entry.source == "custom"


def test_compute_dataset_entry_has_bias_detection(
    synthetic_dataset: Path, zero_bias_dataset: Path
) -> None:
    """Test has_bias_true detection."""
    # Non-zero bias
    entry1 = compute_dataset_entry(synthetic_dataset)
    assert entry1.has_bias_true is True

    # Zero bias
    entry2 = compute_dataset_entry(zero_bias_dataset)
    assert entry2.has_bias_true is False


def test_scan_datasets_finds_all_npz(temp_data_dir: Path) -> None:
    """Test scan_datasets finds all .npz files."""
    # Create multiple datasets
    n = 100
    t = np.linspace(0, 1, n)
    ds = NpzDataset(
        t=t,
        omega_true=np.zeros((n, 3)),
        omega_meas=np.zeros((n, 3)),
        acc_true=np.zeros((n, 3)),
        temp=np.full(n, 25.0),
        quat_true=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        bias_true=np.zeros((n, 3)),
    )

    ds.save(temp_data_dir / "dataset_a.npz")
    ds.save(temp_data_dir / "dataset_b.npz")
    ds.save(temp_data_dir / "dataset_c.npz")

    entries = scan_datasets(temp_data_dir)

    assert len(entries) == 3
    assert [e.name for e in entries] == ["dataset_a", "dataset_b", "dataset_c"]


def test_scan_datasets_empty_directory(tmp_path: Path) -> None:
    """Test scan_datasets returns empty list for empty directory."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    entries = scan_datasets(empty_dir)
    assert entries == []


def test_scan_datasets_nonexistent_directory(tmp_path: Path) -> None:
    """Test scan_datasets returns empty list for nonexistent directory."""
    nonexistent = tmp_path / "does_not_exist"

    entries = scan_datasets(nonexistent)
    assert entries == []


def test_write_and_load_registry_roundtrip(
    synthetic_dataset: Path, zero_bias_dataset: Path, tmp_path: Path
) -> None:
    """Test write_registry and load_registry round-trip."""
    # Compute entries
    entries = [
        compute_dataset_entry(synthetic_dataset),
        compute_dataset_entry(zero_bias_dataset),
    ]

    # Write registry
    registry_path = tmp_path / "test_manifest.json"
    write_registry(entries, registry_path)

    assert registry_path.exists()

    # Load registry
    loaded_entries = load_registry(registry_path)

    assert len(loaded_entries) == 2
    assert loaded_entries[0].name == entries[0].name
    assert loaded_entries[0].sha256 == entries[0].sha256
    assert loaded_entries[1].name == entries[1].name
    assert loaded_entries[1].has_bias_true == entries[1].has_bias_true


def test_write_registry_creates_parent_dirs(tmp_path: Path, synthetic_dataset: Path) -> None:
    """Test write_registry creates parent directories if needed."""
    entries = [compute_dataset_entry(synthetic_dataset)]
    registry_path = tmp_path / "subdir" / "nested" / "manifest.json"

    write_registry(entries, registry_path)

    assert registry_path.exists()


def test_load_registry_missing_file(tmp_path: Path) -> None:
    """Test load_registry raises error for missing file."""
    missing_path = tmp_path / "missing_manifest.json"

    with pytest.raises(FileNotFoundError, match="Registry file not found"):
        load_registry(missing_path)


def test_registry_json_format(synthetic_dataset: Path, tmp_path: Path) -> None:
    """Test registry JSON has correct format."""
    entries = [compute_dataset_entry(synthetic_dataset)]
    registry_path = tmp_path / "manifest.json"

    write_registry(entries, registry_path)

    # Load and inspect raw JSON
    with open(registry_path) as f:
        data = json.load(f)

    assert "version" in data
    assert "generated_at" in data
    assert "datasets" in data
    assert isinstance(data["datasets"], list)
    assert len(data["datasets"]) == 1

    dataset = data["datasets"][0]
    assert "name" in dataset
    assert "path" in dataset
    assert "source" in dataset
    assert "sha256" in dataset
    assert "n_samples" in dataset
    assert "duration_s" in dataset
    assert "dt_s" in dataset
    assert "has_bias_true" in dataset
    assert "created_at" in dataset


def test_compute_dataset_entry_duration_single_sample(temp_data_dir: Path) -> None:
    """Test duration computation for single sample dataset."""
    ds = NpzDataset(
        t=np.array([0.0]),
        omega_true=np.zeros((1, 3)),
        omega_meas=np.zeros((1, 3)),
        acc_true=np.zeros((1, 3)),
        temp=np.array([25.0]),
        quat_true=np.array([[1.0, 0.0, 0.0, 0.0]]),
        bias_true=np.zeros((1, 3)),
    )

    path = temp_data_dir / "single_sample.npz"
    ds.save(path)

    entry = compute_dataset_entry(path)
    assert entry.duration_s == 0.0
    assert entry.dt_s == 0.0


def test_compute_dataset_entry_missing_keys(temp_data_dir: Path) -> None:
    """Test compute_dataset_entry raises error for missing keys."""
    # Create incomplete dataset
    path = temp_data_dir / "incomplete.npz"
    np.savez_compressed(path, t=np.array([0, 1, 2]), omega_true=np.zeros((3, 3)))

    with pytest.raises(ValueError, match="Missing required keys"):
        compute_dataset_entry(path)


def test_compute_dataset_entry_custom_name(synthetic_dataset: Path) -> None:
    """Test compute_dataset_entry with custom name override."""
    entry = compute_dataset_entry(synthetic_dataset, name="custom_name")

    assert entry.name == "custom_name"
    assert entry.source == "custom"  # no longer inferred as synthetic
