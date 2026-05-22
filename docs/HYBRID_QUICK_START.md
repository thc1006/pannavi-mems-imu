# Hybrid ML+ESKF Quick Start

> 5-minute guide to using the Hybrid ML+ESKF filter

## TL;DR

```bash
# Evaluate hybrid filter on demo data
uv run python scripts/evaluate_hybrid.py \
    --data data/demo_imu.npz \
    --model runs/demo/model.pt \
    --normalizer runs/demo/normalizer.npz \
    --config configs/demo.yaml \
    --outdir runs/hybrid_eval

# Check results
cat runs/hybrid_eval/metrics.json
```

## Python API

```python
from mems_ai_calibration.filters.hybrid_eskf import HybridESKF, HybridESKFConfig

# 1. Configure filter
cfg = HybridESKFConfig(
    ml_bias_noise_std=0.001,  # ← tune this for ML trust level
    gyro_noise_std=0.002,
    gyro_bias_rw_std=0.0008,
    accel_noise_std=0.05,
)

# 2. Run filter
hybrid = HybridESKF(cfg)
q_traj = hybrid.run(
    omega_meas=gyro_data,      # (N, 3) rad/s
    acc_meas=accel_data,       # (N, 3) m/s²
    ml_bias_seq=ml_predictions, # (N, 3) rad/s from your ML model
    dt=0.01                    # time step
)

# 3. Get final state
final_quaternion = hybrid.get_quaternion()  # (4,)
final_bias_estimate = hybrid.get_bias()     # (3,)
```

## Tuning `ml_bias_noise_std`

| Value | Meaning | When to Use |
|-------|---------|-------------|
| 0.0001 | Trust ML heavily | ML is very accurate (R² > 0.999) |
| **0.001** | **Balanced** (default) | **Most use cases** |
| 0.01 | Trust ESKF more | ML is noisy or unreliable |
| inf | Disable ML | Pure ESKF (testing/baseline) |

**Quick test**: Run evaluation with different values and compare RMS error.

## How It Works

```
Step 1: Predict with gyro
  ω_corrected = ω_meas - b_g
  q ← q ⊗ exp(ω_corrected · dt)

Step 2: Update with accel (gravity constraint)
  Correct attitude error using accelerometer

Step 3: Update with ML (NEW!)
  Treat ML prediction as noisy observation of bias
  b_g ← (1-K)·b_g + K·b_g_ml
  where K depends on ml_bias_noise_std
```

## Performance

**Demo data (120s, 12k samples)**:

| Method | Final Error | RMS Error |
|--------|-------------|-----------|
| Dead-reckoning | 17.24° | 19.01° |
| ESKF only | 10.21° | 4.69° |
| ML only | 2.68° | 3.17° |
| **Hybrid** | 4.21° | **2.54°** ← smoothest |

**Trade-off**: Hybrid gives up ~1.5° final error for 0.6° better RMS (20% improvement).

## Common Issues

### Q: ML predictions are zero at the beginning?
**A**: Normal. Features need `window` samples to compute. The script holds first prediction constant for early timesteps.

### Q: Hybrid worse than ML-only?
**A**: Check `ml_bias_noise_std`. If too high, ESKF dominates. If too low, may overfit to ML noise.

### Q: How to generate `ml_bias_seq`?
**A**: See `scripts/evaluate_hybrid.py` function `generate_ml_predictions()`. Load model, run inference, align with timesteps.

### Q: Can I use with LSTM instead of MLP?
**A**: Yes! The evaluation script auto-detects model type from config. Just pass your LSTM model.

## Next Steps

1. **Read full docs**: `docs/HYBRID_ESKF.md`
2. **Run example**: `uv run python examples/hybrid_eskf_example.py`
3. **Test on your data**: Modify `scripts/evaluate_hybrid.py`
4. **Tune parameters**: Grid search `ml_bias_noise_std` for your dataset

## Support

- **Tests**: `uv run pytest tests/test_hybrid_eskf.py -v`
- **Docs**: `docs/HYBRID_ESKF.md`
- **Example**: `examples/hybrid_eskf_example.py`
- **Full eval**: `scripts/evaluate_hybrid.py --help`
