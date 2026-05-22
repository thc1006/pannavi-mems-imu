"""TDD RED: Tests for _prepare_raw_sequences in finetune_foundation.py — label denoising support."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from mems_ai_calibration.dataset import NpzDataset, denoise_bias_labels

# Add scripts directory to path for importing
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))


class TestPrepareRawSequences:
    """Tests for _prepare_raw_sequences function with label denoising support."""

    def test_prepare_raw_sequences_with_label_denoise_none(self):
        """When label_denoise='none', last label should equal raw bias without smoothing."""
        # Arrange: Create small NpzDataset with known bias_true
        n = 10
        ds = NpzDataset(
            t=np.arange(n, dtype=np.float64),
            omega_true=np.zeros((n, 3), dtype=np.float64),
            omega_meas=np.random.randn(n, 3).astype(np.float64),
            acc_true=np.random.randn(n, 3).astype(np.float64),
            temp=np.full(n, 25.0, dtype=np.float64),
            quat_true=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float64),
            bias_true=np.random.randn(n, 3).astype(np.float64),  # Known bias
        )
        
        seq_len = 3
        smooth = 0.5
        
        # Import will fail since function doesn't support label_denoise yet (TDD RED)
        from finetune_foundation import _prepare_raw_sequences
        
        # Act: Call with label_denoise='none'
        X, Y = _prepare_raw_sequences(ds, seq_len=seq_len, smooth=smooth, label_denoise="none")
        
        # Assert: Last label in each sequence should equal raw bias at that position (no smoothing)
        n_seq = n - seq_len + 1
        assert X.shape == (n_seq, seq_len, 6), f"Expected X shape {(n_seq, seq_len, 6)}, got {X.shape}"
        assert Y.shape == (n_seq, 3), f"Expected Y shape {(n_seq, 3)}, got {Y.shape}"
        
        # When label_denoise='none', the label should be the raw bias at position i+seq_len-1
        for i in range(n_seq):
            expected_label = ds.bias_true[i + seq_len - 1]
            np.testing.assert_allclose(
                Y[i], expected_label, rtol=1e-5,
                err_msg=f"Sequence {i}: expected raw bias {expected_label}, got {Y[i]}"
            )

    def test_prepare_raw_sequences_with_label_denoise_ema(self):
        """When label_denoise='ema', labels should match denoise_bias_labels with EMA."""
        # Arrange: Create small NpzDataset with known bias_true
        n = 10
        bias_true = np.array([
            [1.0, 2.0, 3.0],
            [1.1, 2.1, 3.1],
            [1.2, 2.2, 3.2],
            [1.3, 2.3, 3.3],
            [1.4, 2.4, 3.4],
            [1.5, 2.5, 3.5],
            [1.6, 2.6, 3.6],
            [1.7, 2.7, 3.7],
            [1.8, 2.8, 3.8],
            [1.9, 2.9, 3.9],
        ], dtype=np.float64)
        
        ds = NpzDataset(
            t=np.arange(n, dtype=np.float64),
            omega_true=np.zeros((n, 3), dtype=np.float64),
            omega_meas=np.random.randn(n, 3).astype(np.float64),
            acc_true=np.random.randn(n, 3).astype(np.float64),
            temp=np.full(n, 25.0, dtype=np.float64),
            quat_true=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float64),
            bias_true=bias_true,
        )
        
        seq_len = 3
        smooth = 0.3
        
        from finetune_foundation import _prepare_raw_sequences
        
        # Act: Call with label_denoise='ema'
        X, Y = _prepare_raw_sequences(ds, seq_len=seq_len, smooth=smooth, label_denoise="ema")
        
        # Assert: Labels should match output from denoise_bias_labels
        expected_denoised = denoise_bias_labels(
            ds.bias_true, method="ema", smooth=smooth,
            savgol_window=21, savgol_polyorder=2  # Not used for EMA
        )
        
        n_seq = n - seq_len + 1
        assert X.shape == (n_seq, seq_len, 6)
        assert Y.shape == (n_seq, 3)
        
        # Each label should be the denoised bias at position i+seq_len-1
        for i in range(n_seq):
            expected_label = expected_denoised[i + seq_len - 1]
            np.testing.assert_allclose(
                Y[i], expected_label, rtol=1e-5,
                err_msg=f"Sequence {i}: expected EMA label {expected_label}, got {Y[i]}"
            )

    def test_prepare_raw_sequences_with_label_denoise_savgol(self):
        """When label_denoise='savgol', labels should match denoise_bias_labels with Savitzky-Golay filter."""
        # Arrange: Create larger dataset for savgol (needs at least 21 samples)
        n = 30
        # Create noisy bias with trend
        t = np.arange(n, dtype=np.float64)
        bias_true = np.column_stack([
            0.1 * t + 0.5 * np.sin(0.3 * t) + 0.05 * np.random.randn(n),
            0.2 * t + 0.3 * np.cos(0.2 * t) + 0.05 * np.random.randn(n),
            -0.05 * t + 0.4 * np.sin(0.4 * t) + 0.05 * np.random.randn(n),
        ])
        
        ds = NpzDataset(
            t=t,
            omega_true=np.zeros((n, 3), dtype=np.float64),
            omega_meas=np.random.randn(n, 3).astype(np.float64),
            acc_true=np.random.randn(n, 3).astype(np.float64),
            temp=np.full(n, 25.0, dtype=np.float64),
            quat_true=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float64),
            bias_true=bias_true,
        )
        
        seq_len = 3
        smooth = 0.1  # Not used for savgol
        savgol_window = 21
        savgol_polyorder = 2
        
        from finetune_foundation import _prepare_raw_sequences
        
        # Act: Call with label_denoise='savgol'
        X, Y = _prepare_raw_sequences(
            ds, seq_len=seq_len, smooth=smooth,
            label_denoise="savgol",
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder
        )
        
        # Assert: Labels should match output from denoise_bias_labels
        expected_denoised = denoise_bias_labels(
            ds.bias_true, method="savgol", smooth=smooth,
            savgol_window=savgol_window, savgol_polyorder=savgol_polyorder
        )
        
        n_seq = n - seq_len + 1
        assert X.shape == (n_seq, seq_len, 6)
        assert Y.shape == (n_seq, 3)
        
        # Each label should be the denoised bias at position i+seq_len-1
        for i in range(n_seq):
            expected_label = expected_denoised[i + seq_len - 1]
            np.testing.assert_allclose(
                Y[i], expected_label, rtol=1e-5,
                err_msg=f"Sequence {i}: expected savgol label {expected_label}, got {Y[i]}"
            )

    def test_prepare_raw_sequences_input_features_unchanged(self):
        """Input features (omega_meas, acc_true) should be concatenated correctly regardless of label_denoise."""
        # Arrange
        n = 10
        omega_meas = np.random.randn(n, 3).astype(np.float64)
        acc_true = np.random.randn(n, 3).astype(np.float64)
        
        ds = NpzDataset(
            t=np.arange(n, dtype=np.float64),
            omega_true=np.zeros((n, 3), dtype=np.float64),
            omega_meas=omega_meas,
            acc_true=acc_true,
            temp=np.full(n, 25.0, dtype=np.float64),
            quat_true=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float64),
            bias_true=np.random.randn(n, 3).astype(np.float64),
        )
        
        seq_len = 3
        
        from finetune_foundation import _prepare_raw_sequences
        
        # Act
        X, Y = _prepare_raw_sequences(ds, seq_len=seq_len, smooth=0.1, label_denoise="ema")
        
        # Assert: First sequence should contain correct omega_meas and acc_true
        expected_raw = np.concatenate([omega_meas, acc_true], axis=1)  # (n, 6)
        expected_seq0 = expected_raw[0:seq_len]  # (seq_len, 6)
        
        np.testing.assert_allclose(
            X[0], expected_seq0, rtol=1e-5,
            err_msg=f"First sequence features don't match expected [omega_meas, acc_true]"
        )

    def test_prepare_raw_sequences_default_parameters(self):
        """Should handle default parameters for backward compatibility (label_denoise defaults to 'ema')."""
        # Arrange
        n = 10
        ds = NpzDataset(
            t=np.arange(n, dtype=np.float64),
            omega_true=np.zeros((n, 3), dtype=np.float64),
            omega_meas=np.random.randn(n, 3).astype(np.float64),
            acc_true=np.random.randn(n, 3).astype(np.float64),
            temp=np.full(n, 25.0, dtype=np.float64),
            quat_true=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float64),
            bias_true=np.random.randn(n, 3).astype(np.float64),
        )
        
        seq_len = 3
        smooth = 0.1
        
        from finetune_foundation import _prepare_raw_sequences
        
        # Act: Call without label_denoise parameter (should default to 'ema' for backward compat)
        # Or could default to current behavior which is inline EMA
        X, Y = _prepare_raw_sequences(ds, seq_len=seq_len, smooth=smooth)
        
        # Assert: Should produce valid output
        n_seq = n - seq_len + 1
        assert X.shape == (n_seq, seq_len, 6)
        assert Y.shape == (n_seq, 3)
        
        # Verify it matches the old EMA behavior (inline EMA smoothing)
        y_raw = ds.bias_true.astype(np.float64)
        y_expected = np.zeros_like(y_raw)
        y_expected[0] = y_raw[0]
        for k in range(1, len(y_raw)):
            y_expected[k] = (1 - smooth) * y_expected[k - 1] + smooth * y_raw[k]
        
        # Check first sequence label
        expected_label = y_expected[seq_len - 1]
        np.testing.assert_allclose(
            Y[0], expected_label, rtol=1e-5,
            err_msg=f"Default behavior should match inline EMA smoothing"
        )
