"""Tests for EuRoC cross-validation script."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mems_ai_calibration.dataset import NpzDataset


def _import_script(script_name: str):
    """Import a script file as a module."""
    script_path = Path(__file__).parent.parent / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[script_name.replace(".py", "")] = module
    spec.loader.exec_module(module)
    return module


def test_script_imports() -> None:
    """Test that script imports work."""
    module = _import_script("cross_validate_euroc.py")

    assert hasattr(module, "main")
    assert hasattr(module, "load_config")
    assert hasattr(module, "ALL_SEQUENCES")


def test_load_config(tmp_path: Path) -> None:
    """Test YAML config loading."""
    module = _import_script("cross_validate_euroc.py")
    load_config = module.load_config

    config = {"seed": 123, "mlp": {"window": 30}}
    cfg_path = tmp_path / "test_config.yaml"

    import yaml

    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f)

    loaded = load_config(cfg_path)
    assert loaded["seed"] == 123
    assert loaded["mlp"]["window"] == 30


def _create_mock_dataset(n_samples: int = 1000, seed: int = 42) -> NpzDataset:
    """Create a small synthetic dataset for testing."""
    rng = np.random.default_rng(seed)
    dt = 0.005  # 200 Hz
    t = np.arange(n_samples) * dt

    omega_true = rng.uniform(-0.1, 0.1, size=(n_samples, 3))
    bias = rng.uniform(-0.01, 0.01, size=(1, 3))
    bias_true = np.tile(bias, (n_samples, 1))
    omega_meas = omega_true + bias_true

    acc_true = rng.uniform(-1, 1, size=(n_samples, 3))
    acc_true[:, 2] = -9.8  # gravity

    # Simple quaternion: no rotation
    quat_true = np.tile([1, 0, 0, 0], (n_samples, 1)).astype(np.float64)

    temp = np.full(n_samples, 25.0)

    return NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=acc_true,
        temp=temp,
        quat_true=quat_true,
        bias_true=bias_true,
    )


def test_main_with_mock_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test main() function with mocked data loading."""
    module = _import_script("cross_validate_euroc.py")

    # Mock config
    mock_cfg = {
        "seed": 42,
        "model_type": "mlp",
        "mlp": {"window": 30, "hidden": [32, 32], "dropout": 0.05, "smooth": 0.1},
        "train": {
            "batch_size": 128,
            "lr": 0.001,
            "epochs": 2,
            "val_split": 0.2,
            "device": "cpu",
        },
    }

    cfg_path = tmp_path / "config.yaml"
    import yaml
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(mock_cfg, f)

    # Create dummy data files with actual data
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for seq in ["V1_02", "V1_03"]:
        ds = _create_mock_dataset(n_samples=500, seed=hash(seq) % 1000)
        np.savez_compressed(
            data_dir / f"euroc_{seq}.npz",
            t=ds.t,
            omega_true=ds.omega_true,
            omega_meas=ds.omega_meas,
            acc_true=ds.acc_true,
            temp=ds.temp,
            quat_true=ds.quat_true,
            bias_true=ds.bias_true,
        )

    out_dir = tmp_path / "cv_out"

    # Mock command line args
    monkeypatch.setattr(
        "sys.argv",
        [
            "cross_validate_euroc.py",
            "--config",
            str(cfg_path),
            "--outdir",
            str(out_dir),
            "--data-dir",
            str(data_dir),
            "--sequences",
            "V1_02",
            "V1_03",
        ],
    )

    # Run main
    module.main()

    # Check report was saved
    report_path = out_dir / "cv_report.json"
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model_type"] == "mlp"
    assert report["n_folds"] == 2
    assert "mean_final_error_deg" in report
    assert "config" in report


def test_cv_report_structure(tmp_path: Path) -> None:
    """Test that CV report has expected structure."""
    from mems_ai_calibration.cross_validation import CVResult, FoldResult

    folds = [
        FoldResult(
            test_room=f"seq{i}",
            train_rooms=[f"seq{j}" for j in range(3) if j != i],
            baseline_final_deg=10.0 + i,
            corrected_final_deg=2.0 + i * 0.5,
            baseline_rms_deg=8.0,
            corrected_rms_deg=1.5,
            improvement_pct=75.0 - i * 5,
            best_val_mse=0.001,
            n_train=800,
            n_test=200,
        )
        for i in range(3)
    ]

    result = CVResult(folds=folds, model_type="lstm")
    report = result.to_dict()

    # Check required fields
    assert "model_type" in report
    assert "n_folds" in report
    assert "mean_baseline_final_deg" in report
    assert "mean_final_error_deg" in report
    assert "std_final_error_deg" in report
    assert "mean_improvement_pct" in report
    assert "std_improvement_pct" in report
    assert "ci_95_lower" in report
    assert "ci_95_upper" in report
    assert "folds" in report

    # Check fold structure
    assert len(report["folds"]) == 3
    fold = report["folds"][0]
    assert "test_room" in fold
    assert "train_rooms" in fold
    assert "baseline_final_deg" in fold
    assert "corrected_final_deg" in fold
    assert "improvement_pct" in fold
    assert "n_train" in fold
    assert "n_test" in fold
