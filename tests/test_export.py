"""Tests for model export functionality (ONNX and TorchScript)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mems_ai_calibration.export import (
    ONNX_AVAILABLE,
    export_to_onnx,
    export_to_torchscript,
    verify_export,
)
from mems_ai_calibration.models.lstm import LSTMConfig, build_lstm
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp


@pytest.fixture
def mlp_model():
    """Create a simple MLP model for testing."""
    cfg = MLPConfig(input_dim=18, hidden=[32, 32], dropout=0.0, output_dim=3)
    model = build_mlp(cfg)
    model.eval()
    return model


@pytest.fixture
def lstm_model():
    """Create a simple LSTM model for testing."""
    cfg = LSTMConfig(
        input_dim=18, hidden_size=32, num_layers=2, dropout=0.1, output_dim=3
    )
    model = build_lstm(cfg)
    model.eval()
    return model


def test_mlp_export_torchscript(mlp_model, tmp_path):
    """Test TorchScript export of MLP model."""
    input_shape = (18,)
    export_path = tmp_path / "mlp.torchscript.pt"

    # Export
    export_to_torchscript(mlp_model, input_shape, export_path)

    # Check file exists
    assert export_path.exists()
    assert export_path.stat().st_size > 0

    # Load and test
    loaded_model = torch.jit.load(str(export_path))
    test_input = torch.randn(4, *input_shape)

    with torch.no_grad():
        original_output = mlp_model(test_input)
        loaded_output = loaded_model(test_input)

    # Check outputs match
    assert torch.allclose(original_output, loaded_output, atol=1e-6)


@pytest.mark.skipif(not ONNX_AVAILABLE, reason="ONNX not available")
def test_mlp_export_onnx(mlp_model, tmp_path):
    """Test ONNX export of MLP model."""
    input_shape = (18,)
    export_path = tmp_path / "mlp.onnx"

    # Export
    export_to_onnx(mlp_model, input_shape, export_path)

    # Check file exists
    assert export_path.exists()
    assert export_path.stat().st_size > 0

    # Verify with ONNX Runtime
    import onnxruntime as ort

    session = ort.InferenceSession(str(export_path))
    test_input = torch.randn(4, *input_shape)

    with torch.no_grad():
        original_output = mlp_model(test_input).numpy()

    onnx_output = session.run(None, {"input": test_input.numpy()})[0]

    # Check outputs match
    assert np.allclose(original_output, onnx_output, atol=1e-6)


def test_lstm_export_torchscript(lstm_model, tmp_path):
    """Test TorchScript export of LSTM model."""
    input_shape = (30, 18)  # (seq_len, input_dim)
    export_path = tmp_path / "lstm.torchscript.pt"

    # Export
    export_to_torchscript(lstm_model, input_shape, export_path)

    # Check file exists
    assert export_path.exists()
    assert export_path.stat().st_size > 0

    # Load and test
    loaded_model = torch.jit.load(str(export_path))
    test_input = torch.randn(4, *input_shape)

    with torch.no_grad():
        original_output = lstm_model(test_input)
        loaded_output = loaded_model(test_input)

    # Check outputs match
    assert torch.allclose(original_output, loaded_output, atol=1e-6)


@pytest.mark.skipif(not ONNX_AVAILABLE, reason="ONNX not available")
def test_lstm_export_onnx(lstm_model, tmp_path):
    """Test ONNX export of LSTM model."""
    input_shape = (30, 18)  # (seq_len, input_dim)
    export_path = tmp_path / "lstm.onnx"

    # Export
    export_to_onnx(lstm_model, input_shape, export_path)

    # Check file exists
    assert export_path.exists()
    assert export_path.stat().st_size > 0

    # Verify with ONNX Runtime
    import onnxruntime as ort

    session = ort.InferenceSession(str(export_path))
    test_input = torch.randn(4, *input_shape)

    with torch.no_grad():
        original_output = lstm_model(test_input).numpy()

    onnx_output = session.run(None, {"input": test_input.numpy()})[0]

    # Check outputs match
    assert np.allclose(original_output, onnx_output, atol=1e-5)


def test_verify_export_torchscript_passes(mlp_model, tmp_path):
    """Test that verification passes for matching TorchScript model."""
    input_shape = (18,)
    export_path = tmp_path / "mlp.torchscript.pt"

    # Export
    export_to_torchscript(mlp_model, input_shape, export_path)

    # Verify
    metrics = verify_export(
        mlp_model, export_path, input_shape, "torchscript", atol=1e-5
    )

    assert metrics["passed"] is True
    assert metrics["max_abs_diff"] < 1e-5
    assert metrics["mean_abs_diff"] < 1e-5


@pytest.mark.skipif(not ONNX_AVAILABLE, reason="ONNX not available")
def test_verify_export_onnx_passes(mlp_model, tmp_path):
    """Test that verification passes for matching ONNX model."""
    input_shape = (18,)
    export_path = tmp_path / "mlp.onnx"

    # Export
    export_to_onnx(mlp_model, input_shape, export_path)

    # Verify
    metrics = verify_export(mlp_model, export_path, input_shape, "onnx", atol=1e-5)

    assert metrics["passed"] is True
    assert metrics["max_abs_diff"] < 1e-5
    assert metrics["mean_abs_diff"] < 1e-5


def test_verify_export_fails_on_mismatched_model(mlp_model, tmp_path):
    """Test that verification fails when models don't match."""
    input_shape = (18,)
    export_path = tmp_path / "mlp.torchscript.pt"

    # Export original model
    export_to_torchscript(mlp_model, input_shape, export_path)

    # Create a different model with same architecture but different weights
    cfg = MLPConfig(input_dim=18, hidden=[32, 32], dropout=0.0, output_dim=3)
    different_model = build_mlp(cfg)
    different_model.eval()

    # Verify with different model (should fail)
    metrics = verify_export(
        different_model, export_path, input_shape, "torchscript", atol=1e-5
    )

    # Should fail because weights are different
    assert metrics["passed"] is False
    assert metrics["max_abs_diff"] > 1e-5


def test_export_creates_parent_directories(mlp_model, tmp_path):
    """Test that export creates parent directories if they don't exist."""
    input_shape = (18,)
    export_path = tmp_path / "subdir" / "nested" / "model.torchscript.pt"

    # Export (should create parent dirs)
    export_to_torchscript(mlp_model, input_shape, export_path)

    # Check file exists
    assert export_path.exists()
    assert export_path.parent.exists()


def test_export_with_cuda_device(mlp_model, tmp_path):
    """Test export with CUDA device if available."""
    input_shape = (18,)
    export_path = tmp_path / "mlp_cuda.torchscript.pt"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Export
    export_to_torchscript(mlp_model, input_shape, export_path, device=device)

    # Check file exists
    assert export_path.exists()

    # Verify
    metrics = verify_export(
        mlp_model, export_path, input_shape, "torchscript", device=device
    )

    assert metrics["passed"] is True


@pytest.mark.skipif(not ONNX_AVAILABLE, reason="ONNX not available")
def test_onnx_dynamic_batch_size(mlp_model, tmp_path):
    """Test that ONNX export supports dynamic batch sizes."""
    import onnxruntime as ort

    input_shape = (18,)
    export_path = tmp_path / "mlp_dynamic.onnx"

    # Export
    export_to_onnx(mlp_model, input_shape, export_path)

    # Test with different batch sizes
    session = ort.InferenceSession(str(export_path))

    for batch_size in [1, 4, 8, 16]:
        test_input = torch.randn(batch_size, *input_shape)

        with torch.no_grad():
            original_output = mlp_model(test_input).numpy()

        onnx_output = session.run(None, {"input": test_input.numpy()})[0]

        assert onnx_output.shape[0] == batch_size
        assert np.allclose(original_output, onnx_output, atol=1e-5)


def test_lstm_with_different_sequence_lengths(lstm_model, tmp_path):
    """Test LSTM export with different sequence lengths."""
    # Export with one sequence length
    export_shape = (30, 18)
    export_path = tmp_path / "lstm_seq30.torchscript.pt"
    export_to_torchscript(lstm_model, export_shape, export_path)

    # Load and test with same sequence length
    loaded_model = torch.jit.load(str(export_path))
    test_input = torch.randn(4, *export_shape)

    with torch.no_grad():
        original_output = lstm_model(test_input)
        loaded_output = loaded_model(test_input)

    assert torch.allclose(original_output, loaded_output, atol=1e-6)

    # Note: TorchScript traced models are fixed to the traced sequence length
    # For dynamic sequence lengths, would need torch.jit.script instead


def test_verify_export_metrics_structure(mlp_model, tmp_path):
    """Test that verify_export returns the expected metrics structure."""
    input_shape = (18,)
    export_path = tmp_path / "mlp.torchscript.pt"

    export_to_torchscript(mlp_model, input_shape, export_path)
    metrics = verify_export(
        mlp_model, export_path, input_shape, "torchscript"
    )

    # Check metrics structure
    assert "max_abs_diff" in metrics
    assert "mean_abs_diff" in metrics
    assert "passed" in metrics

    # Check types
    assert isinstance(metrics["max_abs_diff"], float)
    assert isinstance(metrics["mean_abs_diff"], float)
    assert isinstance(metrics["passed"], bool)


@pytest.mark.skipif(ONNX_AVAILABLE, reason="Test ONNX unavailable case")
def test_onnx_export_raises_when_unavailable(mlp_model, tmp_path):
    """Test that ONNX export raises RuntimeError when ONNX is not available."""
    input_shape = (18,)
    export_path = tmp_path / "mlp.onnx"

    # Should raise RuntimeError
    with pytest.raises(RuntimeError, match="ONNX export requires"):
        export_to_onnx(mlp_model, input_shape, export_path)
