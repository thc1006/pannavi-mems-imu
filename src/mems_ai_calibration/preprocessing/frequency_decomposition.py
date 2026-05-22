from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def laplacian_pyramid_features(
    x: np.ndarray,
    levels: int,
    sigma: float = 2.0,
) -> np.ndarray:
    """Compute Laplacian pyramid-style features for IMU sequences.

    Args:
        x: (N, D) input sequence.
        levels: Number of high-pass levels.
        sigma: Base Gaussian sigma for the low-pass filter.

    Returns:
        (N, D * (levels + 1)) concatenated high-pass bands + final low-pass.
    """
    if levels < 1:
        raise ValueError("levels must be >= 1")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if x.ndim != 2:
        raise ValueError("x must be 2D")

    current = x.astype(np.float64, copy=False)
    bands: list[np.ndarray] = []
    for level in range(levels):
        level_sigma = sigma * (2 ** level)
        low = gaussian_filter1d(current, sigma=level_sigma, axis=0, mode="nearest")
        high = current - low
        bands.append(high)
        current = low
    bands.append(current)
    return np.concatenate(bands, axis=1)
