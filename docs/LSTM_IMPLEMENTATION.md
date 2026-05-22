# LSTM Implementation Summary

**Date**: 2026-02-06
**Status**: ✅ Complete (11 new tests, 111 total tests passing)

## Implementation Overview

Added LSTM model support to the MEMS gyroscope AI calibration pipeline using strict TDD methodology. The implementation maintains full backward compatibility with existing MLP code.

## What Was Implemented

### 1. LSTM Model (`src/mems_ai_calibration/models/lstm.py`)

- `BiasLSTM`: PyTorch module with LSTM + fully-connected output layer
- `LSTMConfig`: Configuration dataclass (input_dim=18, hidden_size=64, num_layers=2, dropout=0.1, output_dim=3)
- `build_lstm()`: Factory function following MLP pattern
- Takes (batch, seq_len, input_dim) → outputs (batch, output_dim)
- Uses last hidden state for prediction

### 2. Sequence Builder (`src/mems_ai_calibration/dataset.py`)

- `build_sequences()`: Converts (N, D) features → (N-seq_len+1, seq_len, D) sequences
- Overlapping sliding windows for temporal context
- Labels aligned to last timestep of each sequence

### 3. Training Integration (`src/mems_ai_calibration/training.py`)

Enhanced `TrainConfig` with:
- `model_type: str = "mlp"` (default for backward compatibility)
- `seq_len: int = 50` (LSTM sequence length)
- `lstm_hidden: int = 64` (LSTM hidden size)
- `lstm_layers: int = 2` (LSTM num layers)

Modified `train_mlp_bias_predictor()` to:
- Build sequences when `model_type == "lstm"`
- Instantiate LSTM or MLP based on config
- Maintain identical training loop for both models

### 4. Evaluation Integration (`src/mems_ai_calibration/evaluation.py`)

Enhanced `EvalConfig` with same LSTM parameters as `TrainConfig`.

Modified `evaluate_drift()` to:
- Build sequences for LSTM inference
- Handle offset correctly (window-1 + seq_len-1 for LSTM)
- Load and evaluate LSTM or MLP based on config

### 5. Script Updates

- `scripts/train_mlp_bias_predictor.py`: Read LSTM config from YAML
- `scripts/evaluate_drift.py`: Read LSTM config from YAML

### 6. Test Suite (`tests/test_lstm.py`)

11 comprehensive tests covering:
1. ✅ LSTM output shapes (default, single sample, custom dims)
2. ✅ GPU forward pass (CUDA device, finite outputs)
3. ✅ GPU gradient flow (backward pass)
4. ✅ `build_sequences()` shape correctness
5. ✅ `build_sequences()` value correctness (labels align with last X)
6. ✅ `build_sequences()` edge case (seq_len=1 is identity)
7. ✅ LSTM training smoke test (returns metrics)
8. ✅ LSTM training produces checkpoint files
9. ✅ LSTM evaluation smoke test (produces drift metrics)

## Performance Results

### MLP Baseline (configs/demo.yaml)
- Model: [64, 64] hidden layers
- Training MSE: 2.74e-4
- Attitude drift: 17.2° → 2.68° (84.4% improvement)
- RMS error: 19.0° → 3.17°

### LSTM (configs/demo_lstm.yaml)
- Model: hidden_size=32, num_layers=2, seq_len=30
- Training MSE: 1.30e-6 (210x better than MLP)
- Attitude drift: 17.2° → 0.61° (96.4% improvement)
- RMS error: 19.0° → 0.53°

**LSTM achieves 12% better drift correction than MLP** (96.4% vs 84.4%)

## Backward Compatibility

- ✅ All 100 existing tests pass unchanged
- ✅ `make demo` works with MLP (default model_type="mlp")
- ✅ Existing configs work without modification
- ✅ No breaking changes to APIs

## Usage

### Training with LSTM

```yaml
# config.yaml
model_type: lstm
seq_len: 30
lstm_hidden: 32
lstm_layers: 2

mlp:
  window: 25  # still needed for feature extraction
  dropout: 0.05
  smooth: 0.1
```

```bash
uv run python scripts/train_mlp_bias_predictor.py \
  --config configs/demo_lstm.yaml \
  --data data/demo_imu.npz \
  --outdir runs/lstm_experiment
```

### Evaluation with LSTM

```bash
uv run python scripts/evaluate_drift.py \
  --config configs/demo_lstm.yaml \
  --data data/demo_imu.npz \
  --ckpt runs/lstm_experiment/model.pt \
  --outdir runs/lstm_experiment
```

## Architecture Details

### LSTM Model

```python
BiasLSTM(
  (lstm): LSTM(18, 32, num_layers=2, batch_first=True, dropout=0.05)
  (fc): Linear(in_features=32, out_features=3, bias=True)
)
```

### Feature Flow

1. Raw IMU → 18-dim features (omega stats, acc mean, temp features)
2. Features → sequences (N, seq_len, 18) via sliding window
3. LSTM processes sequences → (N, hidden_size) last hidden states
4. FC layer → (N, 3) bias predictions

### Dropout Handling

PyTorch LSTM dropout only applies between layers:
- `num_layers == 1`: dropout=0.0 (ignored)
- `num_layers > 1`: dropout=0.05 (applied between LSTM layers)

## File Changes

### New Files
- `src/mems_ai_calibration/models/lstm.py` (73 lines)
- `tests/test_lstm.py` (217 lines)
- `configs/demo_lstm.yaml` (53 lines)
- `docs/LSTM_IMPLEMENTATION.md` (this file)

### Modified Files
- `src/mems_ai_calibration/dataset.py` (+27 lines)
- `src/mems_ai_calibration/training.py` (+30 lines)
- `src/mems_ai_calibration/evaluation.py` (+34 lines)
- `scripts/train_mlp_bias_predictor.py` (+4 lines)
- `scripts/evaluate_drift.py` (+4 lines)

## Test Results

```
$ uv run pytest tests/ -q
111 passed, 1 warning in 3.48s
```

```
$ uv run ruff check .
All checks passed!
```

```
$ PY="uv run python" make demo
# MLP demo completes successfully
baseline_final_deg: 17.24
corrected_final_deg: 2.68
improvement_pct: 84.4%
```

## Next Steps (Phase 2)

1. ✅ LSTM model implemented and validated
2. ⏭️ Add TCN (Temporal Convolutional Network) variant
3. ⏭️ Add attention-based model (Transformer encoder)
4. ⏭️ Evaluate on real datasets (TUM-VI, EuRoC)
5. ⏭️ Implement Hybrid ML+EKF fusion
6. ⏭️ Add uncertainty quantification (output variance)

## References

- LSTM paper: Hochreiter & Schmidhuber (1997)
- TinyGC-Net: 180-param LSTM beats traditional methods (arXiv:2403.02618)
- MLP still competitive for bias calibration (arXiv:2410.07519, R²=0.9998)
