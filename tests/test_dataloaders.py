"""TDD RED: Tests for dataloaders.py — DataLoader factory with worker configuration."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import Dataset, TensorDataset


class DummyDataset(Dataset):
    """Minimal dataset for testing dataloader creation."""
    
    def __init__(self, size=100):
        self.size = size
        self.data = torch.randn(size, 10)
        self.labels = torch.randint(0, 2, (size,))
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


class TestBuildDataloader:
    """Tests for build_dataloader function that configures DataLoader with worker settings."""

    def test_returns_dataloader_instance(self):
        """Should return a torch DataLoader instance."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset(size=50)
        loader = build_dataloader(
            dataset=dataset,
            batch_size=16,
            shuffle=True,
        )
        
        assert isinstance(loader, torch.utils.data.DataLoader)

    def test_sets_num_workers(self):
        """Should set num_workers parameter."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=4,
        )
        
        assert loader.num_workers == 4

    def test_sets_pin_memory(self):
        """Should set pin_memory parameter."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            pin_memory=True,
        )
        
        assert loader.pin_memory is True

    def test_sets_prefetch_factor(self):
        """Should set prefetch_factor when num_workers > 0."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=2,
            prefetch_factor=4,
        )
        
        assert loader.prefetch_factor == 4

    def test_sets_persistent_workers(self):
        """Should set persistent_workers when num_workers > 0."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=2,
            persistent_workers=True,
        )
        
        assert loader.persistent_workers is True

    def test_num_workers_zero_sets_prefetch_factor_none(self):
        """When num_workers=0, prefetch_factor should be None (not applicable)."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=0,
            prefetch_factor=2,  # This should be ignored when num_workers=0
        )
        
        # When num_workers=0, prefetch_factor must be None
        # PyTorch will raise error if prefetch_factor is set with num_workers=0
        assert loader.prefetch_factor is None

    def test_num_workers_zero_sets_persistent_workers_false(self):
        """When num_workers=0, persistent_workers should be False (not applicable)."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=0,
            persistent_workers=True,  # This should be ignored when num_workers=0
        )
        
        # When num_workers=0, persistent_workers must be False
        # PyTorch will raise error if persistent_workers=True with num_workers=0
        assert loader.persistent_workers is False

    def test_num_workers_zero_ignores_both_prefetch_and_persistent(self):
        """When num_workers=0, both prefetch_factor and persistent_workers should be overridden."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=16,
            num_workers=0,
            prefetch_factor=4,
            persistent_workers=True,
        )
        
        assert loader.num_workers == 0
        assert loader.prefetch_factor is None
        assert loader.persistent_workers is False

    def test_respects_batch_size(self):
        """Should respect the batch_size parameter."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset(size=100)
        loader = build_dataloader(
            dataset=dataset,
            batch_size=25,
        )
        
        assert loader.batch_size == 25

    def test_respects_shuffle_parameter(self):
        """Should respect the shuffle parameter."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        
        # Test shuffle=True
        loader_shuffle = build_dataloader(
            dataset=dataset,
            batch_size=32,
            shuffle=True,
        )
        # DataLoader doesn't expose shuffle directly, but we can check sampler
        # When shuffle=True and no sampler provided, uses RandomSampler
        from torch.utils.data import RandomSampler, SequentialSampler
        assert isinstance(loader_shuffle.sampler, RandomSampler) or isinstance(loader_shuffle.batch_sampler.sampler, RandomSampler)
        
        # Test shuffle=False
        loader_no_shuffle = build_dataloader(
            dataset=dataset,
            batch_size=32,
            shuffle=False,
        )
        assert isinstance(loader_no_shuffle.sampler, SequentialSampler) or isinstance(loader_no_shuffle.batch_sampler.sampler, SequentialSampler)

    def test_default_num_workers_is_zero(self):
        """Default num_workers should be 0 if not specified."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
        )
        
        # Default should be 0
        assert loader.num_workers == 0

    def test_default_pin_memory_is_false(self):
        """Default pin_memory should be False if not specified."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
        )
        
        assert loader.pin_memory is False

    def test_default_prefetch_factor_with_workers(self):
        """Default prefetch_factor should be 2 when num_workers > 0 (PyTorch default)."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=2,
        )
        
        # PyTorch default is 2 when num_workers > 0
        assert loader.prefetch_factor == 2

    def test_default_persistent_workers_is_false(self):
        """Default persistent_workers should be False if not specified."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=2,
        )
        
        assert loader.persistent_workers is False

    def test_works_with_tensor_dataset(self):
        """Should work with TensorDataset."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        X = torch.randn(100, 10)
        y = torch.randint(0, 2, (100,))
        dataset = TensorDataset(X, y)
        
        loader = build_dataloader(
            dataset=dataset,
            batch_size=20,
            num_workers=2,
            pin_memory=True,
        )
        
        assert isinstance(loader, torch.utils.data.DataLoader)
        assert loader.batch_size == 20
        assert loader.num_workers == 2
        assert loader.pin_memory is True

    def test_high_num_workers_with_all_options(self):
        """Should handle high num_workers with all performance options enabled."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset(size=1000)
        loader = build_dataloader(
            dataset=dataset,
            batch_size=64,
            num_workers=8,
            pin_memory=True,
            prefetch_factor=4,
            persistent_workers=True,
        )
        
        assert loader.num_workers == 8
        assert loader.pin_memory is True
        assert loader.prefetch_factor == 4
        assert loader.persistent_workers is True

    def test_can_iterate_over_loader(self):
        """Created DataLoader should be iterable."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset(size=50)
        loader = build_dataloader(
            dataset=dataset,
            batch_size=10,
            num_workers=0,  # Use 0 to avoid multiprocessing in tests
        )
        
        # Should be able to iterate
        batch_count = 0
        for batch_data, batch_labels in loader:
            batch_count += 1
            assert batch_data.shape[0] <= 10  # batch size
            assert batch_labels.shape[0] <= 10
        
        assert batch_count == 5  # 50 samples / 10 batch_size

    def test_drop_last_parameter(self):
        """Should support drop_last parameter."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset(size=55)
        
        # With drop_last=True, should drop incomplete batch
        loader_drop = build_dataloader(
            dataset=dataset,
            batch_size=10,
            drop_last=True,
        )
        
        assert loader_drop.drop_last is True
        
        # Count batches
        batch_count = sum(1 for _ in loader_drop)
        assert batch_count == 5  # 55 / 10 = 5 complete batches (drop the last 5 samples)

    def test_collate_fn_parameter(self):
        """Should support custom collate_fn parameter."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        def custom_collate(batch):
            """Custom collate that doubles the data."""
            data, labels = zip(*batch)
            return torch.stack(data) * 2, torch.stack(labels)
        
        dataset = DummyDataset(size=20)
        loader = build_dataloader(
            dataset=dataset,
            batch_size=10,
            collate_fn=custom_collate,
            num_workers=0,
        )
        
        # Should have custom collate_fn set
        assert loader.collate_fn is custom_collate
        
        # Verify it works
        for batch_data, batch_labels in loader:
            # Data should be doubled by custom collate
            assert batch_data.shape[0] == 10
            break

    def test_single_worker_configuration(self):
        """Should properly handle num_workers=1 edge case."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=32,
            num_workers=1,
            prefetch_factor=3,
            persistent_workers=True,
        )
        
        assert loader.num_workers == 1
        assert loader.prefetch_factor == 3
        assert loader.persistent_workers is True

    def test_cuda_pin_memory_optimization(self):
        """pin_memory=True should be properly set for CUDA optimization."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset()
        loader = build_dataloader(
            dataset=dataset,
            batch_size=64,
            num_workers=4,
            pin_memory=True,  # Important for CUDA performance
            prefetch_factor=2,
            persistent_workers=True,
        )
        
        # All CUDA optimizations should be enabled
        assert loader.pin_memory is True
        assert loader.num_workers == 4
        assert loader.prefetch_factor == 2
        assert loader.persistent_workers is True

    def test_validation_loader_configuration(self):
        """Should support typical validation loader config (no shuffle, etc)."""
        from mems_ai_calibration.dataloaders import build_dataloader
        
        dataset = DummyDataset(size=200)
        loader = build_dataloader(
            dataset=dataset,
            batch_size=64,
            shuffle=False,  # Typical for validation
            num_workers=2,
            pin_memory=True,
        )
        
        assert loader.batch_size == 64
        from torch.utils.data import SequentialSampler
        assert isinstance(loader.sampler, SequentialSampler) or isinstance(loader.batch_sampler.sampler, SequentialSampler)
        assert loader.num_workers == 2
        assert loader.pin_memory is True
