# Implementation Snippets: LSTM Failure Modes & Solutions

**Purpose:** Practical code examples for addressing known LSTM failure modes in IMU bias prediction

---

## 1. Robust Loss Function (Handling Anomalies)

### Problem
Standard MSE loss is sensitive to outliers in IMU data (sensor glitches, thermal spikes).

### Solution: Huber Loss + Weighted Sampling

```python
# File: src/mems_ai_calibration/training.py (add to trainer)

import torch
import torch.nn.functional as F
from torch.nn import HuberLoss

class RobustIMUTrainer:
    """Trainer with anomaly-aware loss function."""

    def __init__(self, model, delta=0.5):
        self.model = model
        # Huber loss is less sensitive to outliers than MSE
        # delta=1.0 → transitions from quadratic to linear
        self.loss_fn = HuberLoss(delta=delta, reduction='none')

    def compute_robust_loss(self, predictions, targets, anomaly_mask=None):
        """
        Compute loss with optional outlier weighting.

        Args:
            predictions: (N, 3) predicted biases
            targets: (N, 3) ground truth biases
            anomaly_mask: (N,) boolean, True where samples are anomalous

        Returns:
            scalar loss
        """
        raw_loss = self.loss_fn(predictions, targets)  # (N, 3)

        if anomaly_mask is not None:
            # Downweight anomalous samples
            weights = torch.ones_like(targets)
            weights[anomaly_mask] *= 0.1  # 10% weight for anomalies
            weighted_loss = (raw_loss * weights).mean()
        else:
            weighted_loss = raw_loss.mean()

        return weighted_loss

    def detect_anomalies(self, targets, threshold_std=3.0):
        """
        Simple anomaly detection: flag samples > 3 sigma from rolling mean.

        Args:
            targets: (N, 3) bias labels
            threshold_std: number of standard deviations

        Returns:
            anomaly_mask: (N,) boolean
        """
        # Compute rolling statistics
        window_size = 50  # 50 samples = 0.25s @ 200 Hz
        rolling_mean = targets.unfold(0, window_size, 1).mean(dim=-1)
        rolling_std = targets.unfold(0, window_size, 1).std(dim=-1)

        # Pad to match original length
        rolling_mean = F.pad(rolling_mean, (window_size-1, 0), value=0)
        rolling_std = F.pad(rolling_std, (window_size-1, 0), value=1)

        # Flag outliers
        anomaly_mask = torch.abs(targets - rolling_mean) > threshold_std * rolling_std

        return anomaly_mask.any(dim=1)  # (N,) if any axis is anomalous

# Usage in training loop:
# anomaly_mask = trainer.detect_anomalies(targets_batch)
# loss = trainer.compute_robust_loss(preds, targets, anomaly_mask)
```

---

## 2. Addressing Overfitting: Regularization + Dropout

### Problem
LSTM has many parameters (forget gate, cell state); small datasets → memorization.

### Solution: Aggressive Dropout + Dropout Scheduling

```python
# File: src/mems_ai_calibration/models/lstm.py (modify)

import torch
import torch.nn as nn

class RobustBiasLSTM(nn.Module):
    """LSTM with aggressive dropout and weight decay."""

    def __init__(
        self,
        input_dim=18,
        hidden_dim=32,
        num_layers=2,
        dropout_rate=0.5,
        output_dim=3
    ):
        super().__init__()

        # High dropout to prevent overfitting
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout_rate,  # 0.5 = aggressive
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(p=dropout_rate),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x, hidden_state=None):
        """
        Args:
            x: (B, T, input_dim) where T is sequence length
            hidden_state: optional tuple of (h, c)

        Returns:
            output: (B, output_dim) predicted bias
        """
        lstm_out, hidden_state = self.lstm(x, hidden_state)
        # Use last timestep only
        last_output = lstm_out[:, -1, :]  # (B, hidden_dim)
        bias_pred = self.fc(last_output)  # (B, output_dim)

        return bias_pred

# Usage with L2 regularization:
model = RobustBiasLSTM(dropout_rate=0.5)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01  # L2 regularization
)
```

---

## 3. Addressing Distribution Shift: Domain Randomization

### Problem
Model trained on TUM-VI room1 fails on room2 (different sensor mounting, magnetic field).

### Solution: Augment Training Data with Synthetic Variations

```python
# File: src/mems_ai_calibration/dataset.py (add)

import numpy as np
from scipy.spatial.transform import Rotation

class IMUAugmenter:
    """Apply physically plausible augmentations to IMU data."""

    def __init__(
        self,
        noise_accel_std=0.01,      # 0.01 m/s²
        noise_gyro_std=0.001,      # 0.001 rad/s
        bias_drift_scale=0.0001,   # slow bias drift
        dropout_prob=0.01          # occasional measurement drops
    ):
        self.noise_accel_std = noise_accel_std
        self.noise_gyro_std = noise_gyro_std
        self.bias_drift_scale = bias_drift_scale
        self.dropout_prob = dropout_prob

    def augment_batch(self, omega_meas, acc_meas, temp=None):
        """
        Apply augmentations to IMU batch.

        Args:
            omega_meas: (N, 3) gyro measurements rad/s
            acc_meas: (N, 3) accel measurements m/s²
            temp: (N,) optional temperature

        Returns:
            omega_aug, acc_aug: augmented measurements
        """
        N = omega_meas.shape[0]

        # 1. Add white noise
        omega_aug = omega_meas + np.random.normal(
            0, self.noise_gyro_std, size=omega_meas.shape
        )
        acc_aug = acc_meas + np.random.normal(
            0, self.noise_accel_std, size=acc_meas.shape
        )

        # 2. Add slowly-varying bias drift (low-frequency)
        t = np.arange(N)
        bias_drift = np.sin(2 * np.pi * t / N) * self.bias_drift_scale
        omega_aug[:, 0] += bias_drift  # drift on X axis

        # 3. Random dropout (simulate packet loss)
        dropout_mask = np.random.rand(N) > self.dropout_prob
        omega_aug[~dropout_mask] = omega_meas[~dropout_mask]
        acc_aug[~dropout_mask] = acc_meas[~dropout_mask]

        # 4. Random scaling (sensor miscalibration)
        scale_gyro = np.random.uniform(0.98, 1.02, size=3)
        scale_accel = np.random.uniform(0.98, 1.02, size=3)
        omega_aug *= scale_gyro[None, :]
        acc_aug *= scale_accel[None, :]

        # 5. Rotate coordinate frame (mounting orientation variation)
        rotation = Rotation.random().as_matrix()  # 3x3 rotation
        omega_aug = omega_aug @ rotation.T
        acc_aug = acc_aug @ rotation.T

        return omega_aug, acc_aug

    def augment_label(self, bias_true):
        """
        Augment bias label with synthetic variations.

        Args:
            bias_true: (3,) ground truth bias

        Returns:
            bias_aug: (3,) augmented bias
        """
        # Add temperature-dependent bias shift
        temp_effect = np.random.normal(0, 0.0005, size=3)  # ±0.5 mrad/°C

        bias_aug = bias_true + temp_effect
        return bias_aug

# Usage in training:
augmenter = IMUAugmenter()

for epoch in range(num_epochs):
    for batch_idx, (omega_meas, acc_meas, bias_true) in enumerate(train_loader):
        # Apply augmentation with 50% probability
        if np.random.rand() < 0.5:
            omega_aug, acc_aug = augmenter.augment_batch(omega_meas, acc_meas)
            features = np.hstack([omega_aug, acc_aug, ...])

        # Forward pass
        predictions = model(features)
        loss = loss_fn(predictions, bias_true)
        loss.backward()
        optimizer.step()
```

---

## 4. Long-Sequence LSTM: Truncated Backprop

### Problem
LSTM on long TUM-VI sequences (28k samples) causes memory issues and exploding gradients.

### Solution: Truncated Backprop Through Time (TBPTT)

```python
# File: src/mems_ai_calibration/training.py (add)

class TruncatedBPTTTrainer:
    """Train LSTM with truncated backprop through time."""

    def __init__(
        self,
        model,
        truncation_length=100,  # backprop only 100 timesteps
        learning_rate=0.001,
        gradient_clip=1.0
    ):
        self.model = model
        self.truncation_length = truncation_length
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )
        self.gradient_clip = gradient_clip
        self.loss_fn = torch.nn.MSELoss()

    def train_epoch(self, data_loader):
        """
        Train one epoch with TBPTT.

        Args:
            data_loader: yields (seq_len >= truncation_length, features)
        """
        total_loss = 0
        num_batches = 0

        for batch_idx, (features, targets) in enumerate(data_loader):
            # features: (B, T, D) where T can be very long
            B, T, D = features.shape

            hidden_state = None
            batch_loss = 0

            # Process sequence in chunks of truncation_length
            for t_start in range(0, T - self.truncation_length, self.truncation_length):
                t_end = t_start + self.truncation_length

                # Get chunk
                features_chunk = features[:, t_start:t_end, :]  # (B, trunc, D)
                targets_chunk = targets[:, t_end, :]  # (B, 3) targets at end of chunk

                # Detach hidden state from previous chunk (truncate backprop)
                if hidden_state is not None:
                    hidden_state = tuple(h.detach() for h in hidden_state)

                # Forward pass
                predictions, hidden_state = self.model(features_chunk, hidden_state)

                # Loss on chunk end
                chunk_loss = self.loss_fn(predictions, targets_chunk)
                batch_loss += chunk_loss / (T // self.truncation_length)

            # Backward pass
            self.optimizer.zero_grad()
            batch_loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip
            )

            self.optimizer.step()

            total_loss += batch_loss.item()
            num_batches += 1

        return total_loss / num_batches

# Usage:
trainer = TruncatedBPTTTrainer(
    model=lstm_model,
    truncation_length=100,
    learning_rate=0.001
)

for epoch in range(num_epochs):
    epoch_loss = trainer.train_epoch(train_loader)
    print(f"Epoch {epoch}: loss = {epoch_loss:.4f}")
```

---

## 5. Test-Time Adaptation: Online Learning for Domain Shift

### Problem
Model trained on TUM-VI room1 fails on room5 due to sensor variation.

### Solution: Lightweight Online Adaptation

```python
# File: src/mems_ai_calibration/models/lstm.py (add)

class AdaptiveLSTM(nn.Module):
    """LSTM with online test-time adaptation (TTA)."""

    def __init__(self, base_lstm, adaptation_lr=1e-4):
        super().__init__()
        self.lstm = base_lstm
        self.adaptation_lr = adaptation_lr
        self.tta_optimizer = None

    def enable_adaptation(self):
        """Enable gradients for adaptation parameters."""
        # Only adapt the final linear layer (lightweight)
        for param in self.lstm.fc.parameters():
            param.requires_grad = True

        self.tta_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.lstm.fc.parameters()),
            lr=self.adaptation_lr
        )

    def adapt_step(self, features, self_supervised_target):
        """
        Single adaptation step using self-supervised signal.

        Args:
            features: (B, T, D) input features
            self_supervised_target: (B, 3) target computed without labels
                e.g., residual between consecutive bias estimates
        """
        if self.tta_optimizer is None:
            return

        # Forward pass
        predictions = self.lstm(features)

        # Self-supervised loss: minimize prediction variance
        loss = torch.var(predictions - self_supervised_target)

        # Adaptation step
        self.tta_optimizer.zero_grad()
        loss.backward()
        self.tta_optimizer.step()

# Usage in deployment:
model = AdaptiveLSTM(base_lstm, adaptation_lr=1e-4)
model.enable_adaptation()

# During inference on new domain (e.g., TUM-VI room5):
for batch_idx, (features, _) in enumerate(test_loader):
    # Get prediction
    with torch.no_grad():
        predictions = model.lstm(features)

    # Self-supervised target: expect smooth bias (low variance)
    self_supervised_target = predictions.rolling(window=10).mean()

    # Adapt once per 10 batches (balance adaptation vs stability)
    if batch_idx % 10 == 0:
        model.adapt_step(features, self_supervised_target)
```

---

## 6. Mixture Density Network: Uncertainty Quantification

### Problem
LSTM outputs point estimate; real bias has uncertainty. Need confidence bounds.

### Solution: LSTM + Gaussian Mixture Density Network

```python
# File: src/mems_ai_calibration/models/mixture_lstm.py (new)

import torch
import torch.nn as nn
from torch.distributions import MixtureSameFamily, Normal

class MixtureGaussianLSTM(nn.Module):
    """LSTM that outputs mixture of Gaussians for bias estimation."""

    def __init__(
        self,
        input_dim=18,
        hidden_dim=32,
        num_layers=2,
        num_mixtures=3,  # 3 Gaussian components
        output_dim=3
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3
        )

        # Output layer outputs parameters for mixture
        # For each of 3 axes: mixing coefficients, means, variances
        self.mixture_head = nn.Linear(
            hidden_dim,
            output_dim * (num_mixtures * 3)  # π, μ, σ²
        )

        self.num_mixtures = num_mixtures
        self.output_dim = output_dim

    def forward(self, x):
        """
        Args:
            x: (B, T, input_dim) input features

        Returns:
            mean: (B, output_dim) mean of mixture
            log_var: (B, output_dim) log variance
            mixture_params: dict with mixing coefficients, means, variances
        """
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]  # (B, hidden_dim)

        mixture_out = self.mixture_head(last_output)  # (B, output_dim * num_mix * 3)

        # Reshape to separate mixture components
        B = mixture_out.shape[0]
        mixture_out = mixture_out.view(B, self.output_dim, self.num_mixtures, 3)

        # Extract parameters (with appropriate constraints)
        log_pi = mixture_out[:, :, :, 0]  # (B, output_dim, num_mix)
        mu = mixture_out[:, :, :, 1]      # (B, output_dim, num_mix)
        log_var = mixture_out[:, :, :, 2] # (B, output_dim, num_mix)

        # Softmax for mixing coefficients
        log_pi = torch.nn.functional.log_softmax(log_pi, dim=-1)
        pi = torch.exp(log_pi)

        # Variance must be positive
        var = torch.exp(log_var)

        # Compute mixture mean and variance
        mean = torch.sum(pi * mu, dim=-1)  # (B, output_dim)
        var_mixture = torch.sum(
            pi * (var + mu**2),
            dim=-1
        ) - mean**2
        log_var_mixture = torch.log(var_mixture + 1e-6)

        return mean, log_var_mixture, {
            'pi': pi,
            'mu': mu,
            'var': var
        }

    def nll_loss(self, x, targets):
        """
        Compute negative log-likelihood.

        Args:
            x: (B, T, input_dim) features
            targets: (B, output_dim) ground truth bias

        Returns:
            nll: scalar loss
        """
        mean, log_var, params = self.forward(x)

        # NLL for mixture: -log(sum_k π_k * N(y; μ_k, σ_k²))
        pi = params['pi']          # (B, output_dim, num_mix)
        mu = params['mu']          # (B, output_dim, num_mix)
        var = params['var']        # (B, output_dim, num_mix)

        # Gaussian NLL
        diff = targets.unsqueeze(-1) - mu  # (B, output_dim, num_mix)
        nll_per_component = 0.5 * torch.log(2 * np.pi * var) + \
                           0.5 * diff**2 / var  # (B, output_dim, num_mix)

        # Mixture log-prob: log(sum_k π_k * exp(-nll_k))
        log_mixture = torch.logsumexp(
            torch.log(pi + 1e-6) - nll_per_component,
            dim=-1
        )  # (B, output_dim)

        nll = -log_mixture.mean()

        return nll

# Usage:
model = MixtureGaussianLSTM(num_mixtures=3)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(num_epochs):
    for features, targets in train_loader:
        loss = model.nll_loss(features, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Inference with uncertainty:
with torch.no_grad():
    mean, log_var, params = model(features)
    std = torch.exp(0.5 * log_var)  # (B, output_dim)
    upper_95 = mean + 1.96 * std
    lower_95 = mean - 1.96 * std
    print(f"Predicted bias: {mean[0]:.6f} ± {std[0]:.6f}")
```

---

## 7. Validation: SynTSBench-Style Diagnostic

### Purpose
Systematically test model's ability to handle different temporal patterns.

```python
# File: scripts/test_failure_modes.py (new)

import numpy as np
import matplotlib.pyplot as plt

def generate_synthetic_patterns(length=1000, sr=200):
    """
    Generate synthetic IMU patterns to isolate failure modes.

    Returns:
        patterns: dict of (omega, acc, bias_true) tuples
    """
    t = np.arange(length) / sr
    patterns = {}

    # 1. PURE TREND (slow drift)
    bias_trend = 0.001 * t[:, None]  # 0.001 rad/s per sec
    omega_trend = np.random.normal(0, 0.01, (length, 3)) + bias_trend
    acc_trend = np.random.normal(0, 0.1, (length, 3)) + 9.81
    patterns['trend'] = (omega_trend, acc_trend, bias_trend)

    # 2. PERIODIC (vibration)
    bias_periodic = 0.001 * np.sin(2 * np.pi * 5 * t)[:, None]  # 5 Hz
    omega_periodic = np.random.normal(0, 0.01, (length, 3)) + bias_periodic
    acc_periodic = np.random.normal(0, 0.1, (length, 3)) + 9.81
    patterns['periodic'] = (omega_periodic, acc_periodic, bias_periodic)

    # 3. ANOMALIES (sudden jumps)
    bias_anomaly = np.zeros((length, 3))
    anomaly_indices = np.arange(0, length, length // 5)  # 5 jumps
    for idx in anomaly_indices:
        bias_anomaly[idx:, :] += 0.01  # Jump to +0.01
    omega_anomaly = np.random.normal(0, 0.01, (length, 3)) + bias_anomaly
    acc_anomaly = np.random.normal(0, 0.1, (length, 3)) + 9.81
    patterns['anomaly'] = (omega_anomaly, acc_anomaly, bias_anomaly)

    # 4. HIGH FREQUENCY (noise)
    bias_noise = 0
    omega_noise = np.random.normal(0, 0.05, (length, 3))  # high noise
    acc_noise = np.random.normal(0, 0.5, (length, 3)) + 9.81
    patterns['noise'] = (omega_noise, acc_noise, np.zeros((length, 3)))

    return patterns

def evaluate_on_patterns(model, patterns):
    """Evaluate model on each pattern type."""
    results = {}

    for pattern_name, (omega, acc, bias_true) in patterns.items():
        # Build features
        features = build_features(omega, acc)  # (N, 18)

        # Predict
        with torch.no_grad():
            predictions = model(torch.from_numpy(features).float())

        # Metrics
        mse = np.mean((predictions.numpy() - bias_true)**2)
        mae = np.mean(np.abs(predictions.numpy() - bias_true))

        results[pattern_name] = {
            'mse': mse,
            'mae': mae,
            'predictions': predictions.numpy(),
            'bias_true': bias_true
        }

    return results

def plot_diagnostics(results):
    """Visualize model performance per pattern."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for idx, (pattern_name, metrics) in enumerate(results.items()):
        ax = axes.flatten()[idx]

        pred = metrics['predictions'][:, 0]
        true = metrics['bias_true'][:, 0]

        ax.plot(true, label='ground truth', linewidth=2)
        ax.plot(pred, label='predicted', linestyle='--', linewidth=2)
        ax.set_title(f"{pattern_name}: MSE={metrics['mse']:.6f}")
        ax.set_ylabel('Bias X (rad/s)')
        ax.legend()
        ax.grid()

    plt.tight_layout()
    return fig

# Run diagnostic:
patterns = generate_synthetic_patterns()
results = evaluate_on_patterns(model, patterns)
fig = plot_diagnostics(results)
fig.savefig('failure_mode_analysis.png', dpi=150)

# Summary table:
print("\nPattern Analysis:")
print("-" * 60)
for name, metrics in results.items():
    print(f"{name:15s} | MSE: {metrics['mse']:.6f} | MAE: {metrics['mae']:.6f}")
print("-" * 60)
```

---

## Summary: Which Snippet to Use When?

| Issue | Snippet | Effort | Impact |
|---|---|---|---|
| Outliers in data | Robust Loss (1) | 1 hour | High |
| Overfitting | Dropout + L2 (2) | 30 min | High |
| Distribution shift | Domain Randomization (3) | 2 hours | Very High |
| Long sequences | Truncated BPTT (4) | 1 hour | High |
| Real-world failure | Test-Time Adaptation (5) | 2 hours | Very High |
| Need confidence | Mixture Density (6) | 3 hours | Medium |
| Debugging model | SynTSBench (7) | 2 hours | High |

**Recommended order of implementation:**
1. Start with Robust Loss (1) + Dropout (2)
2. Add Domain Randomization (3) for TUM-VI generalization
3. Use SynTSBench (7) to diagnose remaining failures
4. Deploy Test-Time Adaptation (5) for production robustness

---

**File locations for your project:**

```
src/mems_ai_calibration/
├── training.py               ← Add RobustIMUTrainer (1), TruncatedBPTTTrainer (4)
├── models/
│   ├── lstm.py              ← Modify BiasLSTM (2), add AdaptiveLSTM (5)
│   └── mixture_lstm.py      ← NEW: MixtureGaussianLSTM (6)
├── dataset.py               ← Add IMUAugmenter (3)
└── analysis/
    └── diagnostics.py       ← NEW: SynTSBench evaluation (7)
```

**Integration with existing code:**

All snippets are designed to drop into your current architecture without breaking `make demo` or existing tests. Each adds one capability; mix and match as needed.

