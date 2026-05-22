"""Dataset for self-supervised IMU pretraining.

Converts multiple NPZ files into fixed-length (seq_len, 6) raw IMU subsequences
for Masked IMU Modeling. Each NPZ is processed independently (no cross-file windows).

6-dim = omega_meas[:, :3] + acc_true[:, :3]
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import NpzDataset

logger = logging.getLogger(__name__)


class IMUSequenceDataset(Dataset):
    """Produce (seq_len, 6) raw IMU subsequences from NPZ files.

    Parameters
    ----------
    npz_paths : list of paths to NpzDataset .npz files
    seq_len : window length in timesteps
    stride : step between consecutive windows
    normalize : if True, apply per-channel z-normalization
    """

    def __init__(
        self,
        npz_paths: list[str | Path],
        seq_len: int = 100,
        stride: int = 50,
        normalize: bool = True,
    ) -> None:
        self.seq_len = int(seq_len)
        self.stride = int(stride)

        # Collect all windows across files (no cross-file boundaries)
        self._windows: list[np.ndarray] = []  # each (seq_len, 6), float32
        self._file_boundaries: list[int] = []  # cumulative window count per file

        for path in npz_paths:
            ds = NpzDataset.load(path)
            n = len(ds.t)
            if n < self.seq_len:
                logger.info("Skipping %s: length %d < seq_len %d", path, n, self.seq_len)
                continue

            # 6-dim: omega_meas (3) + acc_true (3)
            raw = np.concatenate(
                [ds.omega_meas[:, :3], ds.acc_true[:, :3]], axis=1,
            ).astype(np.float32)

            starts = range(0, n - self.seq_len + 1, self.stride)
            for s in starts:
                self._windows.append(raw[s : s + self.seq_len])

            self._file_boundaries.append(len(self._windows))

        if not self._windows:
            self._data = np.zeros((0, self.seq_len, 6), dtype=np.float32)
        else:
            self._data = np.stack(self._windows, axis=0)  # (N_total, seq_len, 6)

        # Compute per-channel statistics (over all timesteps of all windows)
        if len(self._data) > 0:
            flat = self._data.reshape(-1, 6)
            self.mu = flat.mean(axis=0).astype(np.float32)
            self.sigma = flat.std(axis=0).astype(np.float32)
            self.sigma = np.where(self.sigma < 1e-8, 1.0, self.sigma)
        else:
            self.mu = np.zeros(6, dtype=np.float32)
            self.sigma = np.ones(6, dtype=np.float32)

        if normalize and len(self._data) > 0:
            self._data = (self._data - self.mu) / self.sigma

        # Free the window list
        self._windows = []

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self._data[idx])  # (seq_len, 6)

    def save_normalizer(self, path: str | Path) -> None:
        """Save mu/sigma for use during fine-tuning."""
        np.savez_compressed(str(path), mu=self.mu, sigma=self.sigma)

    @staticmethod
    def load_normalizer(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Load saved normalizer."""
        d = np.load(str(path))
        return d["mu"], d["sigma"]
