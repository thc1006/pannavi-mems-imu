from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from .preprocessing.frequency_decomposition import laplacian_pyramid_features


@dataclass
class NpzDataset:
    t: np.ndarray  # (N,)
    omega_true: np.ndarray  # (N,3)
    omega_meas: np.ndarray  # (N,3)
    acc_true: np.ndarray  # (N,3)
    temp: np.ndarray  # (N,)
    quat_true: np.ndarray  # (N,4)
    bias_true: np.ndarray  # (N,3)

    @staticmethod
    def load(path: str | Path) -> NpzDataset:
        d = np.load(str(path))
        return NpzDataset(
            t=d["t"],
            omega_true=d["omega_true"],
            omega_meas=d["omega_meas"],
            acc_true=d["acc_true"],
            temp=d["temp"],
            quat_true=d["quat_true"],
            bias_true=d["bias_true"],
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            t=self.t,
            omega_true=self.omega_true,
            omega_meas=self.omega_meas,
            acc_true=self.acc_true,
            temp=self.temp,
            quat_true=self.quat_true,
            bias_true=self.bias_true,
        )


def validate_dataset(ds: NpzDataset, extra_features: np.ndarray | None = None) -> None:
    n = ds.t.shape[0]
    if ds.t.ndim != 1:
        raise ValueError("t must be 1D")

    expected_shapes = {
        "omega_true": (n, 3),
        "omega_meas": (n, 3),
        "acc_true": (n, 3),
        "quat_true": (n, 4),
        "bias_true": (n, 3),
    }
    for name, shape in expected_shapes.items():
        arr = getattr(ds, name)
        if arr.shape != shape:
            raise ValueError(f"{name} shape {arr.shape} != {shape}")

    if ds.temp.shape != (n,):
        raise ValueError(f"temp shape {ds.temp.shape} != ({n},)")

    if n >= 2 and not np.all(np.diff(ds.t) > 0):
        raise ValueError("t must be strictly increasing")

    if not np.isfinite(ds.t).all():
        raise ValueError("t contains non-finite values")

    for name in ("omega_true", "omega_meas", "acc_true", "temp", "quat_true", "bias_true"):
        arr = getattr(ds, name)
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values")

    if extra_features is not None:
        if extra_features.ndim != 2:
            raise ValueError("extra_features must be 2D")
        if extra_features.shape[0] != n:
            raise ValueError(
                f"extra_features length {extra_features.shape[0]} != {n}"
            )
        if not np.isfinite(extra_features).all():
            raise ValueError("extra_features contains non-finite values")


def _ema_smooth(y_raw: np.ndarray, smooth: float) -> np.ndarray:
    y = np.zeros_like(y_raw)
    y[0] = y_raw[0]
    a = float(smooth)
    for k in range(1, len(y_raw)):
        y[k] = (1 - a) * y[k - 1] + a * y_raw[k]
    return y


def _savgol_smooth(
    y_raw: np.ndarray,
    window: int,
    polyorder: int,
) -> np.ndarray:
    if window % 2 == 0:
        raise ValueError("savgol_window must be odd")
    if window < polyorder + 2:
        raise ValueError("savgol_window must be >= polyorder + 2")
    if window >= len(y_raw):
        raise ValueError("savgol_window must be < number of samples")
    return savgol_filter(
        y_raw,
        window_length=window,
        polyorder=polyorder,
        axis=0,
        mode="interp",
    )


def denoise_bias_labels(
    y_raw: np.ndarray,
    method: str,
    smooth: float,
    savgol_window: int,
    savgol_polyorder: int,
) -> np.ndarray:
    method = method.lower()
    if method == "ema":
        return _ema_smooth(y_raw, smooth)
    if method == "savgol":
        return _savgol_smooth(y_raw, savgol_window, savgol_polyorder)
    if method == "none":
        return y_raw
    raise ValueError(f"Unknown label_denoise method: {method}")


def load_extra_features(path: str | Path, key: str = "extra_features") -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Extra features not found: {p}")
    if p.suffix == ".npy":
        return np.load(str(p))
    if p.suffix == ".npz":
        data = np.load(str(p))
        if key not in data:
            raise KeyError(f"Extra features key '{key}' not found in {p}")
        return data[key]
    raise ValueError("extra_features_path must be .npy or .npz")


def build_features_and_labels(
    ds: NpzDataset,
    window: int,
    smooth: float = 0.1,
    *,
    label_denoise: str = "ema",
    savgol_window: int = 31,
    savgol_polyorder: int = 3,
    laplacian_levels: int = 0,
    laplacian_sigma: float = 2.0,
    extra_features: np.ndarray | None = None,
    validate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build compact features for each timestep.

    Features (18-dim):
      - omega_meas_t (3)
      - mean(omega) over window (3)
      - std(omega) over window (3)
      - d_omega (3)
      - mean(acc) over window (3)
      - temp_t, mean(temp), d_temp (3 scalars)

    Labels:
      - denoised bias_true_t (3)
    """
    if extra_features is not None:
        extra_features = np.asarray(extra_features)
    if validate:
        validate_dataset(ds, extra_features=extra_features)
    n = ds.t.shape[0]
    assert window >= 2
    m = n - (window - 1)
    lap_features = None
    if laplacian_levels > 0:
        lap_features = laplacian_pyramid_features(
            ds.omega_meas.astype(np.float64),
            levels=laplacian_levels,
            sigma=laplacian_sigma,
        )
    extra_dim = extra_features.shape[1] if extra_features is not None else 0
    lap_dim = lap_features.shape[1] if lap_features is not None else 0
    X = np.zeros((m, 18 + lap_dim + extra_dim), dtype=np.float32)

    # Denoise the target (helps the model focus on systematic bias instead of white noise)
    y_raw = ds.bias_true.astype(np.float64)
    y = denoise_bias_labels(
        y_raw,
        label_denoise,
        smooth=smooth,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
    )

    # --- Vectorized feature extraction (replaces per-timestep for-loop) ---
    omega = ds.omega_meas.astype(np.float64)
    acc = ds.acc_true.astype(np.float64)
    temp = ds.temp.astype(np.float64)

    # Sliding window views: (m, window, 3) for omega/acc, (m, window) for temp
    from numpy.lib.stride_tricks import sliding_window_view

    om_win = sliding_window_view(omega, window, axis=0)   # (m, 3, window)
    ac_win = sliding_window_view(acc, window, axis=0)      # (m, 3, window)
    temp_win = sliding_window_view(temp, window, axis=0)   # (m, window)

    # omega features — window axis is last (axis=2 for 3D, axis=1 for 1D)
    om_t = omega[window - 1:]                              # (m, 3) current timestep
    om_mean = om_win.mean(axis=2)                          # (m, 3)
    om_std = om_win.std(axis=2)                            # (m, 3)
    dom = omega[window - 1:] - omega[window - 2:-1]        # (m, 3) d_omega

    # acc features
    ac_mean = ac_win.mean(axis=2)                          # (m, 3)

    # temp features
    temp_t = temp[window - 1:]                             # (m,)
    temp_mean = temp_win.mean(axis=1)                      # (m,)
    dtemp = temp[window - 1:] - temp[window - 2:-1]        # (m,)

    # Assemble base 18-dim features
    col = 0
    X[:, col:col+3] = om_t;        col += 3
    X[:, col:col+3] = om_mean;     col += 3
    X[:, col:col+3] = om_std;      col += 3
    X[:, col:col+3] = dom;         col += 3
    X[:, col:col+3] = ac_mean;     col += 3
    X[:, col]   = temp_t;          col += 1
    X[:, col]   = temp_mean;       col += 1
    X[:, col]   = dtemp;           col += 1

    # Optional features
    if lap_features is not None:
        X[:, col:col+lap_dim] = lap_features[window - 1:]
        col += lap_dim
    if extra_features is not None:
        X[:, col:col+extra_dim] = extra_features[window - 1:]
        col += extra_dim

    # Labels: denoised bias at each output timestep
    Y = y[window - 1:].astype(np.float32)

    return X, Y


def build_raw_features_and_labels(
    ds: NpzDataset,
    smooth: float = 0.1,
    *,
    include_temp: bool = True,
    label_denoise: str = "ema",
    savgol_window: int = 31,
    savgol_polyorder: int = 3,
    validate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build raw IMU features without windowed statistics.

    Features (7-dim with temp, 6-dim without):
      - omega_meas (3)
      - acc (3)
      - temp (1, optional)

    Labels:
      - denoised bias_true (3)
    """
    if validate:
        validate_dataset(ds)
    n = ds.t.shape[0]

    n_feat = 7 if include_temp else 6
    X = np.zeros((n, n_feat), dtype=np.float32)
    X[:, :3] = ds.omega_meas.astype(np.float32)
    X[:, 3:6] = ds.acc_true.astype(np.float32)
    if include_temp:
        X[:, 6] = ds.temp.astype(np.float32)

    y_raw = ds.bias_true.astype(np.float64)
    y = denoise_bias_labels(
        y_raw,
        label_denoise,
        smooth=smooth,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
    )
    Y = y.astype(np.float32)

    return X, Y


def build_sequences(
    X: np.ndarray, Y: np.ndarray, seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Create overlapping sequences from feature matrix for LSTM input.

    Args:
        X: (N, D) feature matrix
        Y: (N, C) label matrix
        seq_len: number of timesteps per sequence

    Returns:
        X_seq: (N - seq_len + 1, seq_len, D) sequences
        Y_seq: (N - seq_len + 1, C) labels (last timestep of each sequence)
    """
    N, D = X.shape
    C = Y.shape[1]
    n_seq = N - seq_len + 1

    # Vectorized: sliding_window_view creates (n_seq, seq_len, D) view without copying
    from numpy.lib.stride_tricks import sliding_window_view

    X_seq = np.ascontiguousarray(
        sliding_window_view(X, seq_len, axis=0)  # (n_seq, D, seq_len)
        .transpose(0, 2, 1)                       # (n_seq, seq_len, D)
    )
    Y_seq = Y[seq_len - 1:]  # (n_seq, C) labels from last timestep

    return X_seq, Y_seq
