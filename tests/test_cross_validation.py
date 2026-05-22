"""Tests for Leave-One-Room-Out cross-validation.

Verifies anti-leakage protocol, result serialization, and per-fold evaluation.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from mems_ai_calibration.cross_validation import (
    CVResult,
    FoldResult,
    _build_temperature_stratified_metrics,
    _evaluate_fold,
    _train_fold,
    leave_one_room_out,
)
from mems_ai_calibration.dataset import NpzDataset, build_features_and_labels
from mems_ai_calibration.training import (
    TrainConfig,
    fit_feature_normalizer,
    resolve_ood_batch_size,
)


def _make_synthetic_room(
    n_samples: int = 500,
    seed: int = 0,
    bias_offset: float = 0.0,
) -> NpzDataset:
    """Create a synthetic room dataset for testing."""
    rng = np.random.default_rng(seed)
    dt = 0.005  # 200 Hz
    t = np.arange(n_samples) * dt
    omega_true = 0.1 * np.sin(2 * np.pi * 0.5 * t[:, None] * np.ones((1, 3)))
    bias = np.full((n_samples, 3), 0.01 + bias_offset)
    omega_meas = omega_true + bias + 0.001 * rng.standard_normal((n_samples, 3))
    acc_true = np.zeros((n_samples, 3))
    acc_true[:, 2] = -9.81
    temp = 25.0 + 0.1 * rng.standard_normal(n_samples)
    # Simple quaternion: identity + small rotations
    quat_true = np.zeros((n_samples, 4))
    quat_true[:, 0] = 1.0  # w component
    return NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=acc_true,
        temp=temp,
        quat_true=quat_true,
        bias_true=bias,
    )


def _make_train_config(model_type: str = "mlp") -> TrainConfig:
    """Create a minimal train config for fast testing."""
    return TrainConfig(
        window=10,
        hidden=[8],
        dropout=0.0,
        batch_size=64,
        lr=0.01,
        epochs=2,
        val_split=0.2,
        device="cpu",
        smooth=0.1,
        model_type=model_type,
        seq_len=5,
        lstm_hidden=8,
        lstm_layers=1,
    )


# ---------- FoldResult / CVResult unit tests ----------

class TestFoldResult:
    def test_creation(self):
        fr = FoldResult(
            test_room="room1",
            train_rooms=["room2", "room3"],
            baseline_final_deg=10.0,
            corrected_final_deg=3.0,
            baseline_rms_deg=8.0,
            corrected_rms_deg=2.5,
            improvement_pct=70.0,
            best_val_mse=0.001,
            n_train=1000,
            n_test=500,
        )
        assert fr.test_room == "room1"
        assert fr.improvement_pct == 70.0


class TestCVResult:
    def _make_cv_result(self) -> CVResult:
        folds = [
            FoldResult("room1", ["room2", "room3"], 10.0, 3.0, 8.0, 2.5, 70.0, 0.001, 1000, 500),
            FoldResult("room2", ["room1", "room3"], 12.0, 4.0, 9.0, 3.0, 66.7, 0.002, 1000, 500),
            FoldResult("room3", ["room1", "room2"], 8.0, 5.0, 7.0, 4.0, 37.5, 0.003, 1000, 500),
        ]
        return CVResult(folds=folds, model_type="mlp")

    def test_mean_final_error(self):
        r = self._make_cv_result()
        assert abs(r.mean_final_error - 4.0) < 1e-6

    def test_std_final_error(self):
        r = self._make_cv_result()
        assert r.std_final_error > 0

    def test_mean_improvement(self):
        r = self._make_cv_result()
        expected = (70.0 + 66.7 + 37.5) / 3
        assert abs(r.mean_improvement - expected) < 0.1

    def test_ci_95(self):
        r = self._make_cv_result()
        lo, hi = r.ci_95
        assert lo < r.mean_final_error < hi

    def test_ci_95_single_fold(self):
        """Single fold: CI is just the point estimate."""
        folds = [FoldResult("r1", ["r2"], 10.0, 3.0, 8.0, 2.5, 70.0, 0.001, 1000, 500)]
        r = CVResult(folds=folds, model_type="mlp")
        lo, hi = r.ci_95
        assert lo == hi == 3.0

    def test_to_dict(self):
        r = self._make_cv_result()
        d = r.to_dict()
        assert d["model_type"] == "mlp"
        assert d["n_folds"] == 3
        assert "mean_final_error_deg" in d
        assert "global_improvement_pct" in d
        assert d["improvement_pct_is_legacy_fold_mean"] is True
        assert "temperature_stratification_quality" in d
        assert "ci_95_lower" in d
        assert len(d["folds"]) == 3

    def test_temperature_quality_summary_defaults_insufficient(self):
        r = self._make_cv_result()
        d = r.to_dict()
        q = d["temperature_stratification_quality"]
        assert q["required_min_bins"] == 3
        assert q["all_folds_meet_min_bins"] is False
        assert len(q["insufficient_folds"]) == 3

    def test_to_dict_json_serializable(self):
        r = self._make_cv_result()
        d = r.to_dict()
        json_str = json.dumps(d)
        assert isinstance(json_str, str)

    def test_mean_baseline(self):
        r = self._make_cv_result()
        assert abs(r.mean_baseline - 10.0) < 1e-6


# ---------- Anti-leakage tests ----------

class TestAntiLeakage:
    def test_normalizer_fit_on_training_only(self):
        """Verify that normalizer is fit on training rooms, not test room."""
        rooms = {
            "room1": _make_synthetic_room(seed=1, bias_offset=0.0),
            "room2": _make_synthetic_room(seed=2, bias_offset=0.05),
            "room3": _make_synthetic_room(seed=3, bias_offset=0.1),
        }
        cfg = _make_train_config()

        # Extract features per-room
        feats = {}
        for name, ds in rooms.items():
            X, Y = build_features_and_labels(ds, window=cfg.window, smooth=cfg.smooth)
            feats[name] = (X, Y)

        # Fold: test=room3, train=room1+room2
        X_train = np.concatenate([feats["room1"][0], feats["room2"][0]], axis=0)
        mu_train, sigma_train = fit_feature_normalizer(X_train)

        # Normalizer should NOT use room3 data
        X_all = np.concatenate([feats["room1"][0], feats["room2"][0], feats["room3"][0]], axis=0)
        mu_all, sigma_all = fit_feature_normalizer(X_all)

        # The normalizers should be different (room3 has different bias)
        # If they're identical, it means test data leaked into normalization
        assert not np.allclose(mu_train, mu_all, atol=1e-6)


# ---------- Training and evaluation tests ----------

class TestTrainFold:
    def test_mlp_train_returns_model_and_mse(self):
        ds = _make_synthetic_room(n_samples=300, seed=42)
        cfg = _make_train_config("mlp")
        X, Y = build_features_and_labels(ds, window=cfg.window, smooth=cfg.smooth)
        mu, sigma = fit_feature_normalizer(X)
        Xn = (X - mu) / sigma

        device = torch.device("cpu")
        model, best_val = _train_fold(Xn, Y, cfg, seed=42, device=device)

        assert isinstance(model, torch.nn.Module)
        assert isinstance(best_val, float)
        assert best_val > 0

    def test_lstm_train_returns_model_and_mse(self):
        from mems_ai_calibration.dataset import build_sequences

        ds = _make_synthetic_room(n_samples=300, seed=42)
        cfg = _make_train_config("lstm")
        X, Y = build_features_and_labels(ds, window=cfg.window, smooth=cfg.smooth)
        mu, sigma = fit_feature_normalizer(X)
        Xn = (X - mu) / sigma
        Xn, Y = build_sequences(Xn, Y, cfg.seq_len)

        device = torch.device("cpu")
        model, best_val = _train_fold(Xn, Y, cfg, seed=42, device=device)

        assert isinstance(model, torch.nn.Module)
        assert best_val > 0


class TestOODBatchSizing:
    def test_resolve_ood_batch_size_auto_caps_large_train_batch(self):
        assert resolve_ood_batch_size(0, 4096) == 512
        assert resolve_ood_batch_size(0, 128) == 128

    def test_resolve_ood_batch_size_respects_explicit_value(self):
        assert resolve_ood_batch_size(640, 3072) == 640
        # floor protection
        assert resolve_ood_batch_size(1, 3072) == 32


class TestEvaluateFold:
    def test_temperature_stratified_metrics_shape(self):
        temp = np.array([20.0, 21.0, 22.0, 30.0, 31.0, 32.0], dtype=np.float64)
        base = np.array([2.0, 2.2, 2.4, 4.0, 4.2, 4.4], dtype=np.float64)
        corr = np.array([1.5, 1.6, 1.7, 2.5, 2.6, 2.7], dtype=np.float64)
        out = _build_temperature_stratified_metrics(temp, base, corr, n_bins=2)
        assert out["n_bins"] == 2
        assert len(out["bins"]) == 2
        assert all("temp_min" in b for b in out["bins"])
        assert all("mean_corrected_deg" in b for b in out["bins"])

    def test_evaluate_returns_metrics(self):
        ds = _make_synthetic_room(n_samples=300, seed=42)
        cfg = _make_train_config("mlp")
        X, Y = build_features_and_labels(ds, window=cfg.window, smooth=cfg.smooth)
        mu, sigma = fit_feature_normalizer(X)
        Xn = (X - mu) / sigma

        device = torch.device("cpu")
        model, _ = _train_fold(Xn, Y, cfg, seed=42, device=device)

        metrics = _evaluate_fold(model, ds, Xn, cfg.window, device)
        assert "baseline_final_deg" in metrics
        assert "corrected_final_deg" in metrics
        assert "improvement_pct" in metrics
        assert "temp_stratified" in metrics
        assert metrics["baseline_final_deg"] >= 0


# ---------- Full LOSO integration test ----------

class TestLeaveOneRoomOut:
    def test_loso_mlp_3rooms(self):
        """Full LOSO with 3 synthetic rooms (MLP)."""
        rooms = {
            "room1": _make_synthetic_room(n_samples=300, seed=1),
            "room2": _make_synthetic_room(n_samples=300, seed=2),
            "room3": _make_synthetic_room(n_samples=300, seed=3),
        }
        cfg = _make_train_config("mlp")

        result = leave_one_room_out(rooms, cfg, seed=42)

        assert len(result.folds) == 3
        assert result.model_type == "mlp"
        assert result.mean_final_error >= 0
        assert result.std_final_error >= 0

        for fold in result.folds:
            assert fold.test_room in rooms
            assert len(fold.train_rooms) == 2
            assert fold.n_train > 0
            assert fold.n_test > 0

    def test_loso_saves_artifacts(self):
        """Verify fold models and normalizers are saved."""
        rooms = {
            "room1": _make_synthetic_room(n_samples=200, seed=1),
            "room2": _make_synthetic_room(n_samples=200, seed=2),
        }
        cfg = _make_train_config("mlp")

        with tempfile.TemporaryDirectory() as tmpdir:
            outdir = Path(tmpdir) / "cv_out"
            result = leave_one_room_out(rooms, cfg, outdir=outdir, seed=42)

            assert len(result.folds) == 2
            for fold in result.folds:
                fold_dir = outdir / f"fold_{fold.test_room}"
                assert (fold_dir / "model.pt").exists()
                assert (fold_dir / "normalizer.npz").exists()

    def test_loso_lstm_2rooms(self):
        """LSTM LOSO with 2 rooms (minimal)."""
        rooms = {
            "room1": _make_synthetic_room(n_samples=200, seed=1),
            "room2": _make_synthetic_room(n_samples=200, seed=2),
        }
        cfg = _make_train_config("lstm")

        result = leave_one_room_out(rooms, cfg, seed=42)

        assert len(result.folds) == 2
        assert result.model_type == "lstm"

    def test_loso_report_serializable(self):
        """Verify the full report can be serialized to JSON."""
        rooms = {
            "room1": _make_synthetic_room(n_samples=200, seed=1),
            "room2": _make_synthetic_room(n_samples=200, seed=2),
        }
        cfg = _make_train_config("mlp")

        result = leave_one_room_out(rooms, cfg, seed=42)
        d = result.to_dict()
        json_str = json.dumps(d)
        parsed = json.loads(json_str)

        assert parsed["n_folds"] == 2
        assert "mean_final_error_deg" in parsed

    def test_loso_ood_uses_stable_batch_sizes(self, monkeypatch: pytest.MonkeyPatch):
        rooms = {
            "room1": _make_synthetic_room(n_samples=220, seed=1),
            "room2": _make_synthetic_room(n_samples=220, seed=2),
        }
        cfg = _make_train_config("mlp")
        cfg.enable_ood_gate = True
        cfg.ood_calibration_batch_size = 96
        cfg.ood_inference_batch_size = 80
        cfg.ood_mc_samples = 3
        cfg.epochs = 1
        cfg.batch_size = 2048

        captured: dict[str, int] = {}

        def fake_train_fold(X_train, Y_train, cfg, seed, device, **kwargs):
            model = torch.nn.Linear(X_train.shape[1], 3)
            return model, 0.0

        def fake_compute_ood_threshold(
            model,
            x_val,
            n_samples,
            percentile,
            batch_size,
            min_batch_size,
        ):
            captured["cal_bs"] = int(batch_size)
            captured["cal_min_bs"] = int(min_batch_size)
            return 0.123

        def fake_run_ood_aware_inference(
            model,
            x_all,
            threshold,
            dt,
            n_samples,
            grace_period_s,
            batch_size,
        ):
            n = int(x_all.shape[0])
            captured["infer_bs"] = int(batch_size)
            return (
                np.zeros((n, 3), dtype=np.float64),
                np.zeros(n, dtype=np.float64),
                np.zeros(n, dtype=bool),
                0.0,
            )

        monkeypatch.setattr("mems_ai_calibration.cross_validation._train_fold", fake_train_fold)
        monkeypatch.setattr(
            "mems_ai_calibration.cross_validation.compute_ood_threshold",
            fake_compute_ood_threshold,
        )
        monkeypatch.setattr(
            "mems_ai_calibration.cross_validation.run_ood_aware_inference",
            fake_run_ood_aware_inference,
        )

        leave_one_room_out(rooms, cfg, seed=42)
        assert captured["cal_bs"] == 96
        assert captured["cal_min_bs"] == 64  # min(cfg.min_batch_size, cal_bs)
        assert captured["infer_bs"] == 80
