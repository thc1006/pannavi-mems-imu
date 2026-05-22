"""Multi-dataset loader for unified training across datasets.

Loads multiple NpzDataset files, extracts features independently per dataset
(preventing cross-dataset window leakage), and provides a unified
torch Dataset for training.

Usage
-----
>>> specs = [
...     DatasetSpec("euroc_V1_02", "data/euroc_V1_02.npz", "euroc", weight=1.0),
...     DatasetSpec("tumvi_room1", "data/tumvi_room1_gtsam.npz", "tumvi", weight=0.5),
... ]
>>> multi_ds = MultiNpzDataset(specs, window=50, smooth=0.1, seq_len=200, model_type="lstm")
>>> loader = DataLoader(multi_ds, batch_size=64, sampler=multi_ds.weighted_sampler())
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .dataset import (
    NpzDataset,
    build_features_and_labels,
    build_sequences,
    load_extra_features,
)
from .training import fit_feature_normalizer


@dataclass
class DatasetSpec:
    """Specification for a single dataset in a multi-dataset loader."""

    name: str
    path: str  # Path to .npz file
    source: str  # "synthetic" | "tumvi" | "euroc" | "custom"
    weight: float = 1.0  # Sampling weight for curriculum learning
    extra_features_path: str | None = None
    extra_features_key: str = "extra_features"


class MultiNpzDataset(Dataset):
    """Unified dataset combining multiple NpzDataset sources.

    Features are extracted per-dataset independently to prevent
    cross-dataset window leakage.

    Attributes:
        X: Normalized feature matrix (flat or sequences).
        Y: Label matrix.
        mu: Feature mean (fitted on all data).
        sigma: Feature std (fitted on all data).
        dataset_indices: Array mapping each sample to its source dataset index.
        spec_names: List of dataset names in order.
    """

    def __init__(
        self,
        specs: list[DatasetSpec],
        window: int,
        smooth: float = 0.1,
        label_denoise: str = "ema",
        savgol_window: int = 31,
        savgol_polyorder: int = 3,
        laplacian_levels: int = 0,
        laplacian_sigma: float = 2.0,
        seq_len: int = 50,
        model_type: str = "mlp",
        validate: bool = True,
    ):
        """Initialize multi-dataset loader.

        Args:
            specs: List of DatasetSpec defining which datasets to load.
            window: Feature extraction window size.
            smooth: EMA smoothing for bias labels.
            seq_len: Sequence length for LSTM/TCN (ignored for MLP).
            model_type: "mlp", "lstm", or "tcn".
        """
        self.specs = specs
        self.model_type = model_type
        self.seq_len = seq_len
        self.spec_names = [s.name for s in specs]

        # Extract features per-dataset independently
        per_ds_X: list[np.ndarray] = []
        per_ds_Y: list[np.ndarray] = []
        per_ds_idx: list[np.ndarray] = []

        for i, spec in enumerate(specs):
            ds = NpzDataset.load(spec.path)
            extra = None
            if spec.extra_features_path:
                extra = load_extra_features(
                    spec.extra_features_path,
                    key=spec.extra_features_key,
                )
            X, Y = build_features_and_labels(
                ds,
                window=window,
                smooth=smooth,
                label_denoise=label_denoise,
                savgol_window=savgol_window,
                savgol_polyorder=savgol_polyorder,
                laplacian_levels=laplacian_levels,
                laplacian_sigma=laplacian_sigma,
                extra_features=extra,
                validate=validate,
            )

            if model_type in ("lstm", "tcn", "transformer") and len(X) >= seq_len:
                X, Y = build_sequences(X, Y, seq_len)

            per_ds_X.append(X)
            per_ds_Y.append(Y)
            per_ds_idx.append(np.full(len(X), i, dtype=np.int64))

        # Concatenate
        self._X_raw = np.concatenate(per_ds_X, axis=0)
        self.Y = np.concatenate(per_ds_Y, axis=0)
        self.dataset_indices = np.concatenate(per_ds_idx, axis=0)

        # Fit normalizer on all data
        if model_type in ("lstm", "tcn", "transformer"):
            # Flatten sequences for normalizer: (N, seq, D) -> (N*seq, D)
            flat = self._X_raw.reshape(-1, self._X_raw.shape[-1])
            self.mu, self.sigma = fit_feature_normalizer(flat)
            # Normalize per-feature (broadcast over seq dim)
            self.X = (self._X_raw - self.mu) / self.sigma
        else:
            self.mu, self.sigma = fit_feature_normalizer(self._X_raw)
            self.X = (self._X_raw - self.mu) / self.sigma

        # Store per-dataset sizes for weighted sampling
        self._per_ds_sizes = [len(x) for x in per_ds_X]
        self._weights = [s.weight for s in specs]

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.X[idx]).float(),
            torch.from_numpy(self.Y[idx]).float(),
        )

    def weighted_sampler(self, num_samples: int | None = None) -> WeightedRandomSampler:
        """Create a weighted random sampler for curriculum learning.

        Samples from each dataset proportional to its weight / size ratio.

        Args:
            num_samples: Total samples per epoch (default: len(self)).

        Returns:
            WeightedRandomSampler instance.
        """
        sample_weights = np.zeros(len(self), dtype=np.float64)
        for i, (size, weight) in enumerate(
            zip(self._per_ds_sizes, self._weights, strict=True)
        ):
            mask = self.dataset_indices == i
            sample_weights[mask] = weight / max(size, 1)

        # Normalize
        sample_weights /= sample_weights.sum()

        n = num_samples if num_samples is not None else len(self)
        return WeightedRandomSampler(
            weights=sample_weights.tolist(),
            num_samples=n,
            replacement=True,
        )

    @staticmethod
    def from_registry(
        registry_path: Path,
        source_filter: str | None = None,
        window: int = 50,
        smooth: float = 0.1,
        label_denoise: str = "ema",
        savgol_window: int = 31,
        savgol_polyorder: int = 3,
        laplacian_levels: int = 0,
        laplacian_sigma: float = 2.0,
        seq_len: int = 50,
        model_type: str = "mlp",
        weight: float = 1.0,
        validate: bool = True,
    ) -> MultiNpzDataset:
        """Create MultiNpzDataset from a dataset registry file.

        Args:
            registry_path: Path to registry JSON file.
            source_filter: Only include datasets with this source (e.g. "euroc").
            window: Feature extraction window size.
            smooth: EMA smoothing.
            seq_len: Sequence length for LSTM/TCN.
            model_type: Model type ("mlp", "lstm", "tcn").
            weight: Uniform weight for all datasets.

        Returns:
            MultiNpzDataset with all matching datasets.
        """
        from .registry import load_registry

        entries = load_registry(registry_path)
        if source_filter:
            entries = [e for e in entries if e.source == source_filter]

        specs = [
            DatasetSpec(name=e.name, path=e.path, source=e.source, weight=weight)
            for e in entries
        ]

        return MultiNpzDataset(
            specs=specs,
            window=window,
            smooth=smooth,
            label_denoise=label_denoise,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
            laplacian_levels=laplacian_levels,
            laplacian_sigma=laplacian_sigma,
            seq_len=seq_len,
            model_type=model_type,
            validate=validate,
        )

    @staticmethod
    def from_data_dir(
        data_dir: Path,
        pattern: str = "*.npz",
        window: int = 50,
        smooth: float = 0.1,
        label_denoise: str = "ema",
        savgol_window: int = 31,
        savgol_polyorder: int = 3,
        laplacian_levels: int = 0,
        laplacian_sigma: float = 2.0,
        seq_len: int = 50,
        model_type: str = "mlp",
        weight: float = 1.0,
        validate: bool = True,
    ) -> MultiNpzDataset:
        """Create MultiNpzDataset from a directory of .npz files.

        Args:
            data_dir: Directory containing .npz files.
            pattern: Glob pattern for dataset files.
            window: Feature extraction window size.
            smooth: EMA smoothing.
            seq_len: Sequence length for LSTM/TCN.
            model_type: Model type.
            weight: Uniform weight for all datasets.

        Returns:
            MultiNpzDataset with all matching datasets.
        """
        paths = sorted(data_dir.glob(pattern))
        specs = []
        for p in paths:
            # Infer source from filename
            name = p.stem
            source = "euroc" if "euroc" in name else "tumvi" if "tumvi" in name else "custom"
            specs.append(DatasetSpec(name=name, path=str(p), source=source, weight=weight))

        return MultiNpzDataset(
            specs=specs, window=window, smooth=smooth,
            label_denoise=label_denoise,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
            laplacian_levels=laplacian_levels,
            laplacian_sigma=laplacian_sigma,
            seq_len=seq_len,
            model_type=model_type,
            validate=validate,
        )
