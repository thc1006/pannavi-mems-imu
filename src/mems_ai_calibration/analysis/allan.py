"""Allan variance analysis for IMU noise characterization.

References:
    - IEEE Std 952-1997: Allan Variance method for characterizing
      stability in the frequency domain
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AllanResult:
    """Results from Allan deviation analysis.

    Attributes:
        tau: Averaging times in seconds, shape (K,)
        adev: Allan deviation values, shape (K,) or (K, n_axes)
        arw: Angle Random Walk in rad/s/√Hz
        bias_instability: Bias instability in rad/s
        tau_bi: Averaging time at bias instability in seconds
    """

    tau: np.ndarray
    adev: np.ndarray
    arw: float
    bias_instability: float
    tau_bi: float


def compute_allan_deviation(
    data: np.ndarray,
    dt: float,
    max_clusters: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute overlapping Allan deviation.

    Algorithm (overlapping Allan variance):
        σ²_A(τ) = 1 / (2(N-2m)τ²) * Σ(θ[k+2m] - 2θ[k+m] + θ[k])²
        where τ = m·dt, θ is the angle integral of the input

    Args:
        data: Sensor data in rad/s, shape (N,) or (N, n_axes)
        dt: Sampling period in seconds
        max_clusters: Maximum number of averaging time points (log-spaced)

    Returns:
        tau: Averaging times in seconds, shape (K,)
        adev: Allan deviation values, shape (K,) or (K, n_axes)
    """
    if data.ndim == 1:
        data = data[:, np.newaxis]

    N = len(data)

    # Compute angle (integral of angular rate)
    theta = np.cumsum(data, axis=0) * dt

    # Generate log-spaced cluster sizes
    m_max = N // 3  # Maximum cluster size (at least 3 clusters needed)
    m_values = np.unique(np.logspace(0, np.log10(m_max), max_clusters).astype(int))
    m_values = m_values[m_values >= 1]

    tau = m_values * dt
    adev = np.zeros((len(m_values),) + data.shape[1:])

    for i, m in enumerate(m_values):
        # Overlapping Allan variance formula
        # σ²(τ) = 1/(2τ²(N-2m)) * Σ(θ[k+2m] - 2θ[k+m] + θ[k])²
        tau_val = m * dt

        # Second-order difference
        diff = theta[2 * m :] - 2 * theta[m : -m] + theta[: len(theta) - 2 * m]

        # Allan variance -> Allan deviation
        adev[i] = np.sqrt(np.mean(diff**2, axis=0) / (2 * tau_val**2))

    # Squeeze back to 1D if single axis
    if adev.shape[1] == 1:
        adev = adev[:, 0]

    return tau, adev


def extract_noise_params(tau: np.ndarray, adev: np.ndarray) -> dict:
    """Extract noise parameters from Allan deviation curve.

    Args:
        tau: Averaging times in seconds, shape (K,)
        adev: Allan deviation values, shape (K,) or (K, n_axes)

    Returns:
        Dictionary with keys:
            - arw: Angle Random Walk (value at τ=1s on -1/2 slope fit)
            - bias_instability: Minimum of Allan deviation
            - tau_bi: Averaging time at bias instability
    """
    # Handle multi-axis by taking first axis (or mean) for parameter extraction
    if adev.ndim == 2:
        adev_1d = adev[:, 0]
    else:
        adev_1d = adev

    # Bias instability: minimum of the curve
    idx_min = np.argmin(adev_1d)
    bias_instability = float(adev_1d[idx_min])
    tau_bi = float(tau[idx_min])

    # ARW: fit -1/2 slope to short-τ region (first 20% of points)
    # On log-log: log(adev) = -0.5 * log(tau) + log(ARW)
    # ARW = adev at τ=1s
    n_short = max(3, len(tau) // 5)
    log_tau = np.log10(tau[:n_short])
    log_adev = np.log10(adev_1d[:n_short])

    # Linear fit in log-log space
    coeffs = np.polyfit(log_tau, log_adev, 1)
    # ARW = 10^(intercept) where intercept is value at log(tau)=0 (tau=1s)
    arw = float(10 ** coeffs[1])

    return {"arw": arw, "bias_instability": bias_instability, "tau_bi": tau_bi}


def analyze_imu_noise(
    data: np.ndarray,
    dt: float,
    axis_names: list[str] | None = None,
    outdir: str | Path | None = None,
    max_clusters: int = 100,
) -> AllanResult:
    """Full Allan variance analysis pipeline.

    Args:
        data: Gyro data in rad/s, shape (N,) or (N, n_axes)
        dt: Sampling period in seconds
        axis_names: Names for each axis (default: ["x", "y", "z"])
        outdir: If provided, save plot to outdir/allan_deviation.png
        max_clusters: Number of log-spaced tau points

    Returns:
        AllanResult with tau, adev, and extracted noise parameters
    """
    # Compute Allan deviation
    tau, adev = compute_allan_deviation(data, dt, max_clusters=max_clusters)

    # Extract noise parameters
    params = extract_noise_params(tau, adev)

    # Create result object
    result = AllanResult(
        tau=tau,
        adev=adev,
        arw=params["arw"],
        bias_instability=params["bias_instability"],
        tau_bi=params["tau_bi"],
    )

    # Generate plot if requested
    if outdir is not None:
        _plot_allan_deviation(result, axis_names, outdir)

    return result


def _plot_allan_deviation(
    result: AllanResult,
    axis_names: list[str] | None,
    outdir: str | Path,
) -> None:
    """Generate Allan deviation plot and save to file."""
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Handle multi-axis plotting
    if result.adev.ndim == 2:
        n_axes = result.adev.shape[1]
        if axis_names is None:
            axis_names = [f"axis_{i}" for i in range(n_axes)]

        for i in range(n_axes):
            ax.loglog(
                result.tau,
                result.adev[:, i],
                linewidth=1.5,
                label=axis_names[i],
            )
    else:
        ax.loglog(result.tau, result.adev, "b-", linewidth=1.5, label="Allan Deviation")

    # Mark bias instability
    ax.axhline(
        result.bias_instability,
        color="r",
        linestyle="--",
        alpha=0.7,
        label=f"BI={result.bias_instability:.2e}",
    )

    ax.set_xlabel("Averaging Time τ (s)")
    ax.set_ylabel("Allan Deviation (rad/s)")
    ax.set_title("Allan Deviation Analysis")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    plot_path = outdir / "allan_deviation.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
