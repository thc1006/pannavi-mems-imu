"""Tests for the manifest module.

Test-Driven Development: These tests are written BEFORE implementation.
"""

import json
from datetime import datetime, timezone

from mems_ai_calibration.manifest import (
    build_manifest,
    generate_run_id,
    write_manifest,
)


def test_build_manifest_keys(tmp_path):
    """Returned dict has all required top-level keys."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"fake npz data")

    config = {"model": {"hidden": [64, 64]}, "training": {"epochs": 10}}
    train_report = {"best_val_mse": 0.01, "train_size": 100, "val_size": 20}

    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config=config,
        data_path=data_file,
        train_report=train_report,
    )

    required_keys = {
        "run_id",
        "created_at",
        "git_sha",
        "git_dirty",
        "seed",
        "hardware",
        "data",
        "config",
        "results",
    }
    assert set(manifest.keys()) == required_keys


def test_build_manifest_git_sha_format(tmp_path):
    """git_sha is a string, length <= 12."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"fake npz data")

    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config={},
        data_path=data_file,
        train_report={},
    )

    assert isinstance(manifest["git_sha"], str)
    assert len(manifest["git_sha"]) <= 12
    # Should be "unknown" or a valid git short hash
    assert manifest["git_sha"] == "unknown" or len(manifest["git_sha"]) >= 7


def test_build_manifest_created_at_iso(tmp_path):
    """created_at is valid ISO 8601 with timezone."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"fake npz data")

    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config={},
        data_path=data_file,
        train_report={},
    )

    # Should be parseable as ISO 8601
    created_at = manifest["created_at"]
    parsed = datetime.fromisoformat(created_at)
    assert parsed.tzinfo is not None  # Must have timezone
    # Should be recent (within last minute)
    now = datetime.now(tz=timezone.utc)
    assert (now - parsed).total_seconds() < 60


def test_build_manifest_config_is_deep_copy(tmp_path):
    """Modifying original config doesn't affect manifest."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"fake npz data")

    config = {"model": {"hidden": [64, 64]}, "training": {"epochs": 10}}
    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config=config,
        data_path=data_file,
        train_report={},
    )

    # Modify original config
    config["model"]["hidden"].append(128)
    config["training"]["epochs"] = 999

    # Manifest should be unchanged
    assert manifest["config"]["model"]["hidden"] == [64, 64]
    assert manifest["config"]["training"]["epochs"] == 10


def test_build_manifest_data_sha256(tmp_path):
    """sha256 is 16 chars hex string."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"some test data for hashing")

    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config={},
        data_path=data_file,
        train_report={},
    )

    sha256 = manifest["data"]["sha256"]
    assert isinstance(sha256, str)
    assert len(sha256) == 16
    # Should be valid hex
    int(sha256, 16)  # Raises ValueError if not hex


def test_build_manifest_results_merged(tmp_path):
    """train_report + eval_metrics are merged correctly."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"fake npz data")

    train_report = {
        "best_val_mse": 0.01,
        "train_size": 100,
        "val_size": 20,
        "final_epoch": 50,
    }
    eval_metrics = {
        "baseline_final_deg": 17.2,
        "corrected_final_deg": 3.8,
        "improvement_pct": 77.9,
    }

    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config={},
        data_path=data_file,
        train_report=train_report,
        eval_metrics=eval_metrics,
    )

    results = manifest["results"]
    # Should contain all keys from both dicts
    assert results["best_val_mse"] == 0.01
    assert results["train_size"] == 100
    assert results["val_size"] == 20
    assert results["final_epoch"] == 50
    assert results["baseline_final_deg"] == 17.2
    assert results["corrected_final_deg"] == 3.8
    assert results["improvement_pct"] == 77.9


def test_write_manifest_creates_file(tmp_path):
    """File exists and is valid JSON."""
    manifest = {
        "run_id": "test_run",
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "seed": 42,
        "config": {"model": "mlp"},
    }

    outdir = tmp_path / "runs" / "test"
    outdir.mkdir(parents=True)

    manifest_path = write_manifest(manifest, outdir)

    # File should exist
    assert manifest_path.exists()
    assert manifest_path.name == "manifest.json"
    assert manifest_path.parent == outdir

    # Should be valid JSON
    with open(manifest_path) as f:
        loaded = json.load(f)
    assert loaded["run_id"] == "test_run"
    assert loaded["seed"] == 42


def test_generate_run_id_format():
    """Matches pattern YYYYMMDD_HHMM_{model}_{dataset}."""
    run_id = generate_run_id(model_name="mlp", dataset_tag="synthetic")

    # Should be like "20260206_2205_mlp_synthetic"
    parts = run_id.split("_")
    assert len(parts) == 4

    date_part, time_part, model_part, dataset_part = parts

    # Date part: 8 digits
    assert len(date_part) == 8
    assert date_part.isdigit()
    # Should be valid date
    year = int(date_part[:4])
    month = int(date_part[4:6])
    day = int(date_part[6:8])
    assert 2020 <= year <= 2030
    assert 1 <= month <= 12
    assert 1 <= day <= 31

    # Time part: 4 digits
    assert len(time_part) == 4
    assert time_part.isdigit()
    hour = int(time_part[:2])
    minute = int(time_part[2:4])
    assert 0 <= hour <= 23
    assert 0 <= minute <= 59

    # Model and dataset parts
    assert model_part == "mlp"
    assert dataset_part == "synthetic"


def test_build_manifest_hardware_fields(tmp_path):
    """Hardware section contains device, cuda_version, torch_version."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"fake npz data")

    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config={},
        data_path=data_file,
        train_report={},
    )

    hardware = manifest["hardware"]
    assert "device" in hardware
    assert "cuda_version" in hardware
    assert "torch_version" in hardware

    # device should be string (e.g., "cpu" or "NVIDIA ...")
    assert isinstance(hardware["device"], str)
    # torch_version should be string
    assert isinstance(hardware["torch_version"], str)
    # cuda_version can be None or string
    assert hardware["cuda_version"] is None or isinstance(
        hardware["cuda_version"], str
    )


def test_build_manifest_data_fields(tmp_path):
    """Data section contains path and sha256."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"test data")

    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config={},
        data_path=data_file,
        train_report={},
    )

    data = manifest["data"]
    assert "path" in data
    assert "sha256" in data
    assert data["path"] == str(data_file)


def test_build_manifest_eval_metrics_optional(tmp_path):
    """eval_metrics is optional, results should still work."""
    data_file = tmp_path / "test.npz"
    data_file.write_bytes(b"fake npz data")

    train_report = {"best_val_mse": 0.01, "train_size": 100}

    # Without eval_metrics
    manifest = build_manifest(
        run_id="test_run",
        seed=42,
        config={},
        data_path=data_file,
        train_report=train_report,
        eval_metrics=None,
    )

    # Should only have train_report keys
    results = manifest["results"]
    assert results["best_val_mse"] == 0.01
    assert results["train_size"] == 100
    assert len(results) == 2
