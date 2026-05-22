"""Tests for Allan variance analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mems_ai_calibration.analysis.allan import (
    AllanResult,
    analyze_imu_noise,
    compute_allan_deviation,
    extract_noise_params,
)


def _make_white_noise(
    n: int = 100000,
    dt: float = 0.01,
    std: float = 0.002,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Generate white noise signal for testing."""
    rng = np.random.default_rng(seed)
    return rng.normal(0, std, n), dt


def _make_random_walk(
    n: int = 100000,
    dt: float = 0.01,
    std: float = 0.0008,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Generate random walk signal (integrated white noise) for testing."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, std * np.sqrt(dt), n)), dt


def test_compute_adev_shape_1d() -> None:
    """Test that (N,) input gives (K,) output."""
    data, dt = _make_white_noise(n=10000, dt=0.01)
    tau, adev = compute_allan_deviation(data, dt, max_clusters=50)

    assert tau.ndim == 1
    assert adev.ndim == 1
    assert len(tau) == len(adev)
    assert len(tau) > 0
    assert len(tau) <= 50


def test_compute_adev_shape_3d() -> None:
    """Test that (N,3) input gives (K,3) output."""
    data1, dt = _make_white_noise(n=10000, dt=0.01, seed=42)
    data2, _ = _make_white_noise(n=10000, dt=0.01, seed=43)
    data3, _ = _make_white_noise(n=10000, dt=0.01, seed=44)
    data = np.column_stack([data1, data2, data3])

    tau, adev = compute_allan_deviation(data, dt, max_clusters=50)

    assert tau.ndim == 1
    assert adev.ndim == 2
    assert adev.shape[1] == 3
    assert len(tau) == adev.shape[0]


def test_compute_adev_tau_monotonic() -> None:
    """Test that tau values are strictly increasing."""
    data, dt = _make_white_noise(n=10000, dt=0.01)
    tau, _ = compute_allan_deviation(data, dt, max_clusters=50)

    assert np.all(np.diff(tau) > 0), "tau values must be strictly increasing"


def test_compute_adev_white_noise_slope() -> None:
    """Test that white noise has slope ≈ -0.5 in log-log plot."""
    data, dt = _make_white_noise(n=100000, dt=0.01, std=0.002)
    tau, adev = compute_allan_deviation(data, dt, max_clusters=80)

    # Fit slope in log-log space over short-τ region (first 30%)
    n_fit = max(5, int(0.3 * len(tau)))
    log_tau = np.log10(tau[:n_fit])
    log_adev = np.log10(adev[:n_fit])

    # Linear fit: log(adev) = slope * log(tau) + intercept
    coeffs = np.polyfit(log_tau, log_adev, 1)
    slope = coeffs[0]

    # White noise should have slope ≈ -0.5
    assert -0.6 < slope < -0.4, f"Expected slope ≈ -0.5, got {slope:.3f}"


def test_compute_adev_random_walk_slope() -> None:
    """Test that random walk (integrated white noise) has slope ≈ +0.5."""
    data, dt = _make_random_walk(n=100000, dt=0.01, std=0.0008)
    tau, adev = compute_allan_deviation(data, dt, max_clusters=80)

    # Fit slope in log-log space over long-τ region (last 30%)
    n_fit = max(5, int(0.3 * len(tau)))
    log_tau = np.log10(tau[-n_fit:])
    log_adev = np.log10(adev[-n_fit:])

    coeffs = np.polyfit(log_tau, log_adev, 1)
    slope = coeffs[0]

    # Random walk should have slope ≈ +0.5
    assert 0.3 < slope < 0.7, f"Expected slope ≈ +0.5 for random walk, got {slope:.3f}"


def test_extract_noise_params_keys() -> None:
    """Test that extract_noise_params returns expected keys."""
    data, dt = _make_white_noise(n=50000, dt=0.01)
    tau, adev = compute_allan_deviation(data, dt, max_clusters=50)

    params = extract_noise_params(tau, adev)

    assert isinstance(params, dict)
    assert "arw" in params
    assert "bias_instability" in params
    assert "tau_bi" in params
    assert all(isinstance(v, float) for v in params.values())


def test_extract_noise_params_white_noise_arw() -> None:
    """Test that ARW for white noise is approximately noise_std."""
    std = 0.002
    data, dt = _make_white_noise(n=100000, dt=0.01, std=std)
    tau, adev = compute_allan_deviation(data, dt, max_clusters=80)

    params = extract_noise_params(tau, adev)
    arw = params["arw"]

    # For white noise: ARW ≈ std * sqrt(dt)
    # At τ=1s on -1/2 slope, adev(1) ≈ std / sqrt(1/dt) * sqrt(1) = std * sqrt(dt)
    expected_arw = std * np.sqrt(dt)

    # Allow 50% tolerance due to finite sample size and overlapping estimator
    assert 0.5 * expected_arw < arw < 2.0 * expected_arw, \
        f"Expected ARW ≈ {expected_arw:.2e}, got {arw:.2e}"


def test_analyze_imu_noise_returns_result() -> None:
    """Test that analyze_imu_noise returns AllanResult with correct fields."""
    data, dt = _make_white_noise(n=50000, dt=0.01)

    result = analyze_imu_noise(data, dt, max_clusters=50)

    assert isinstance(result, AllanResult)
    assert hasattr(result, "tau")
    assert hasattr(result, "adev")
    assert hasattr(result, "arw")
    assert hasattr(result, "bias_instability")
    assert hasattr(result, "tau_bi")

    assert isinstance(result.tau, np.ndarray)
    assert isinstance(result.adev, np.ndarray)
    assert isinstance(result.arw, float)
    assert isinstance(result.bias_instability, float)
    assert isinstance(result.tau_bi, float)


def test_analyze_imu_noise_plot(tmp_path: Path) -> None:
    """Test that analyze_imu_noise creates allan_deviation.png when outdir provided."""
    data, dt = _make_white_noise(n=30000, dt=0.01)

    result = analyze_imu_noise(data, dt, outdir=tmp_path, max_clusters=50)

    assert isinstance(result, AllanResult)

    plot_file = tmp_path / "allan_deviation.png"
    assert plot_file.exists(), "Plot file should be created when outdir is provided"
    assert plot_file.stat().st_size > 0, "Plot file should not be empty"


def test_analyze_imu_noise_3axis_with_names(tmp_path: Path) -> None:
    """Test analyze_imu_noise with 3-axis data and axis names."""
    data1, dt = _make_white_noise(n=20000, dt=0.01, seed=42)
    data2, _ = _make_white_noise(n=20000, dt=0.01, seed=43)
    data3, _ = _make_white_noise(n=20000, dt=0.01, seed=44)
    data = np.column_stack([data1, data2, data3])

    result = analyze_imu_noise(
        data, dt, axis_names=["roll", "pitch", "yaw"], outdir=tmp_path, max_clusters=40
    )

    assert isinstance(result, AllanResult)
    assert result.adev.ndim == 2
    assert result.adev.shape[1] == 3

    plot_file = tmp_path / "allan_deviation.png"
    assert plot_file.exists()
