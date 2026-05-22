"""DataLoader factory with worker configuration.

Provides build_dataloader function that handles PyTorch DataLoader creation
with proper worker settings and handles edge cases (num_workers=0).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.utils.data import DataLoader, Dataset


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int | None = 2,
    persistent_workers: bool = False,
    drop_last: bool = False,
    collate_fn: Callable | None = None,
    **kwargs: Any,
) -> DataLoader:
    """Build a DataLoader with proper worker configuration.

    Args:
        dataset: PyTorch Dataset to load from.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle data at each epoch.
        num_workers: Number of worker processes for data loading (default: 0).
        pin_memory: If True, pin memory for faster GPU transfer (default: False).
        prefetch_factor: Number of batches to prefetch per worker (default: 2).
            Only applies when num_workers > 0. Automatically set to None when num_workers=0.
        persistent_workers: Keep workers alive between epochs (default: False).
            Only applies when num_workers > 0. Automatically set to False when num_workers=0.
        drop_last: Drop last incomplete batch (default: False).
        collate_fn: Custom collate function (default: None).
        **kwargs: Additional arguments passed to DataLoader.

    Returns:
        Configured DataLoader instance.

    Note:
        When num_workers=0, prefetch_factor and persistent_workers are automatically
        overridden to None/False respectively, as they're not applicable for single-process loading.
    """
    # Handle num_workers=0 edge case: prefetch_factor and persistent_workers must be disabled
    if num_workers == 0:
        prefetch_factor = None
        persistent_workers = False

    # Build kwargs for DataLoader
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
        **kwargs,
    }

    # Add worker-specific args only when num_workers > 0
    if num_workers > 0:
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor
        if persistent_workers:
            loader_kwargs["persistent_workers"] = persistent_workers

    # Add collate_fn if provided
    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn

    return DataLoader(dataset, **loader_kwargs)
