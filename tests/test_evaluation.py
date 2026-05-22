"""TDD tests for evaluation.py — drift evaluation with GPU inference."""

import json

import numpy as np
import pytest
import torch

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.evaluation import EvalConfig, evaluate_drift
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor

DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"


def _small_dataset(n=300):
    rng = np.random.default_rng(42)
    bias = np.full((n, 3), 0.01, dtype=np.float64)
    omega_true = np.zeros((n, 3), dtype=np.float64)
    omega_true[:, 2] = 0.3
    omega_meas = omega_true + bias + rng.standard_normal((n, 3)) * 0.001
    return NpzDataset(
        t=np.arange(n, dtype=np.float64) * 0.01,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=np.tile([0.0, 0.0, -9.81], (n, 1)),
        temp=25.0 + rng.standard_normal(n) * 2.0,
        quat_true=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float64),
        bias_true=bias,
    )


def _train_small_model(ds, tmp_path):
    cfg = TrainConfig(
        window=5, hidden=[16, 16], dropout=0.0,
        batch_size=64, lr=0.005, epochs=5, val_split=0.2,
        device=DEVICE_STR,
    )
    train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
    return tmp_path / "model.pt", tmp_path / "normalizer.npz"


class TestEvaluateDrift:
    def test_produces_all_metric_keys(self, tmp_path):
        ds = _small_dataset()
        ckpt, norm = _train_small_model(ds, tmp_path / "train")

        ec = EvalConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            device=DEVICE_STR, plot=False,
        )
        metrics = evaluate_drift(ds, ec, ckpt, norm, outdir=tmp_path / "eval")

        expected_keys = {
            "baseline_final_deg",
            "corrected_final_deg",
            "baseline_rms_deg",
            "corrected_rms_deg",
            "improvement_pct",
        }
        assert set(metrics.keys()) == expected_keys

    def test_metrics_are_finite(self, tmp_path):
        ds = _small_dataset()
        ckpt, norm = _train_small_model(ds, tmp_path / "train")

        ec = EvalConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            device=DEVICE_STR, plot=False,
        )
        metrics = evaluate_drift(ds, ec, ckpt, norm, outdir=tmp_path / "eval")

        for key, val in metrics.items():
            assert np.isfinite(val), f"{key} is not finite: {val}"

    def test_metrics_json_written(self, tmp_path):
        ds = _small_dataset()
        ckpt, norm = _train_small_model(ds, tmp_path / "train")

        ec = EvalConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            device=DEVICE_STR, plot=False,
        )
        evaluate_drift(ds, ec, ckpt, norm, outdir=tmp_path / "eval")

        metrics_path = tmp_path / "eval" / "metrics.json"
        assert metrics_path.exists()
        loaded = json.loads(metrics_path.read_text())
        assert "improvement_pct" in loaded

    def test_baseline_has_positive_error(self, tmp_path):
        ds = _small_dataset()
        ckpt, norm = _train_small_model(ds, tmp_path / "train")

        ec = EvalConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            device=DEVICE_STR, plot=False,
        )
        metrics = evaluate_drift(ds, ec, ckpt, norm, outdir=tmp_path / "eval")
        assert metrics["baseline_final_deg"] > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_evaluation_on_gpu(self, tmp_path):
        ds = _small_dataset()
        ckpt, norm = _train_small_model(ds, tmp_path / "train")

        ec = EvalConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            device="cuda", plot=False,
        )
        metrics = evaluate_drift(ds, ec, ckpt, norm, outdir=tmp_path / "eval")
        assert np.isfinite(metrics["improvement_pct"])
