# Training Hyperparameters: Technical Implementation Reference

**Purpose**: Ready-to-use code snippets and configuration templates based on validated production hyperparameters.

---

## Part 1: PyTorch Training Loop Template

### Minimal Production-Safe Configuration

```python
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import numpy as np

class IMUTrainingPipeline:
    """Production-grade LSTM/MLP training for IMU time-series."""

    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device

        # Hyperparameters (from validated sources)
        self.lr = 1e-3              # Recommended default for IMU tasks
        self.batch_size = 32        # Conservative for small-medium datasets
        self.epochs = 200           # Early stopping usually stops before
        self.weight_decay = 1e-4    # L2 regularization (AdamW only)
        self.grad_clip = 1.0        # Essential for RNNs
        self.es_patience = 10       # Early stopping patience (epochs)

    def setup_optimizer_scheduler(self):
        """AdamW optimizer + Cosine Annealing + Linear Warmup."""

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,  # Decoupled weight decay
            betas=(0.9, 0.999),              # Default, rarely changed
            eps=1e-8                         # Numerical stability
        )

        # Cosine annealing (total_epochs - warmup_epochs)
        warmup_epochs = int(0.1 * self.epochs)  # 10% warmup
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.epochs - warmup_epochs,
            eta_min=1e-5  # Minimum learning rate
        )

        return optimizer, scheduler, warmup_epochs

    def train_epoch(self, train_loader, optimizer, criterion):
        """Single training epoch with gradient clipping."""

        self.model.train()
        total_loss = 0

        for batch_idx, (X, y) in enumerate(train_loader):
            X, y = X.to(self.device), y.to(self.device)

            # Forward pass
            optimizer.zero_grad()
            y_pred = self.model(X)
            loss = criterion(y_pred, y)

            # Backward pass
            loss.backward()

            # Gradient clipping (critical for LSTM)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.grad_clip
            )

            optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    @torch.no_grad()
    def validate(self, val_loader, criterion):
        """Validation without gradient tracking."""

        self.model.eval()
        total_loss = 0

        for X, y in val_loader:
            X, y = X.to(self.device), y.to(self.device)
            y_pred = self.model(X)
            loss = criterion(y_pred, y)
            total_loss += loss.item()

        return total_loss / len(val_loader)

    def train(self, train_loader, val_loader, criterion=None):
        """Full training loop with early stopping and warmup."""

        if criterion is None:
            criterion = nn.MSELoss()

        optimizer, scheduler, warmup_epochs = self.setup_optimizer_scheduler()

        best_val_loss = float('inf')
        patience_counter = 0
        training_history = {'train_loss': [], 'val_loss': [], 'lr': []}

        for epoch in range(self.epochs):
            # Linear warmup for first N epochs
            if epoch < warmup_epochs:
                lr = self.lr * (epoch / warmup_epochs)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
            else:
                scheduler.step(epoch - warmup_epochs)

            # Training
            train_loss = self.train_epoch(train_loader, optimizer, criterion)

            # Validation
            val_loss = self.validate(val_loader, criterion)

            # Track metrics
            current_lr = optimizer.param_groups[0]['lr']
            training_history['train_loss'].append(train_loss)
            training_history['val_loss'].append(val_loss)
            training_history['lr'].append(current_lr)

            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:3d} | "
                      f"Train: {train_loss:.6f} | "
                      f"Val: {val_loss:.6f} | "
                      f"LR: {current_lr:.2e}")

            # Early stopping
            if val_loss < best_val_loss - 1e-3:  # min_delta=1e-3
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_model.pt')
            else:
                patience_counter += 1

            if patience_counter >= self.es_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        # Restore best model
        self.model.load_state_dict(torch.load('best_model.pt'))
        return training_history

    def validate_gradient_distribution(self, batch_loader):
        """Diagnostic: Check gradient norms before setting clipping threshold."""

        self.model.train()
        grad_norms = []

        for X, y in batch_loader:
            X, y = X.to(self.device), y.to(self.device)
            optimizer = torch.optim.AdamW(self.model.parameters())

            y_pred = self.model(X)
            loss = nn.MSELoss()(y_pred, y)
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=float('inf')
            )
            grad_norms.append(grad_norm.item())

        grad_norms = np.array(grad_norms)
        print(f"Gradient norm statistics (before clipping):")
        print(f"  Mean: {grad_norms.mean():.4f}")
        print(f"  Median: {np.median(grad_norms):.4f}")
        print(f"  95th percentile: {np.percentile(grad_norms, 95):.4f}")
        print(f"  Max: {grad_norms.max():.4f}")
        print(f"  Recommendation: Set clip_threshold = {2 * np.percentile(grad_norms, 95):.2f}")

        return grad_norms
```

---

## Part 2: Model Configurations by Task

### MLP Bias Predictor (Phase 1)

```yaml
# configs/mlp_bias_predictor.yaml
# Based on arXiv:2410.07519 (MEMS Gyroscope Multi-Feature Calibration)

model:
  type: "mlp"
  input_dim: 18          # Engineered features (omega stats + accel + temp)
  hidden_dims: [64, 64]
  output_dim: 3          # 3D bias vector
  activation: "relu"
  dropout: 0.2           # Between hidden layers only

training:
  optimizer: "adamw"
  learning_rate: 1.0e-3
  weight_decay: 1.0e-4   # L2 regularization (critical with AdamW)
  batch_size: 32
  epochs: 200
  gradient_clip: 1.0

  scheduler:
    type: "cosine_annealing"
    warmup_epochs: 20    # 10% of total
    eta_min: 1.0e-5

  early_stopping:
    patience: 10
    min_delta: 1.0e-3

loss: "mse"              # Mean Squared Error
```

---

### LSTM for Sequence-to-Scalar (Phase 2)

```yaml
# configs/lstm_bias_predictor.yaml
# Based on Attention-Conv-LSTM (Frontiers 2022) + Road Surface Classification (Sci Rep 2025)

model:
  type: "lstm"
  input_dim: 6           # Raw gyro + accel (3 + 3)
  hidden_dim: 128        # Balance capacity vs. overfitting
  num_layers: 2
  dropout: 0.2           # Non-recurrent (between LSTM layers)
  recurrent_dropout: 0.1 # Variational dropout (same mask across time)

  attention: true        # Optional: add attention mechanism
  output_dim: 3          # Bias vector

training:
  optimizer: "adamw"
  learning_rate: 1.0e-3
  weight_decay: 1.0e-4
  batch_size: 32
  epochs: 200
  gradient_clip: 1.0     # Essential for RNNs

  scheduler:
    type: "cosine_annealing"
    warmup_epochs: 20
    eta_min: 1.0e-5

  early_stopping:
    patience: 10
    min_delta: 1.0e-3

data:
  window_length: 128     # Sequence length (100–200 typical)
  normalization: "layernorm"  # Per-example; NOT BatchNorm

loss: "mse"
```

---

### CNN+LSTM Hybrid (Phase 2)

```yaml
# configs/cnn_lstm_hybrid.yaml
# Based on Road Surface Classification (Nature Sci Rep 2025)

model:
  type: "cnn_lstm"

  cnn:
    input_channels: 3     # 3D gyroscope
    num_filters: [16, 32, 64]
    kernel_sizes: [3, 3, 3]
    stride: 1
    dropout: 0.2

  lstm:
    input_dim: 64         # Output of final CNN layer
    hidden_dim: 64
    num_layers: 1
    dropout: 0.2

  output_dim: 3

training:
  optimizer: "adamw"
  learning_rate: 1.0e-3
  weight_decay: 1.0e-4
  batch_size: 32
  epochs: 200
  gradient_clip: 1.0

  scheduler:
    type: "cosine_annealing"
    warmup_epochs: 20
    eta_min: 1.0e-5

  early_stopping:
    patience: 10

data:
  window_length: 216     # Multi-head architecture: 3 × 72-sample windows
```

---

### Transfer Learning with TartanIMU (Phase 3)

```yaml
# configs/tartanimu_finetuning.yaml
# CVPR 2025: TartanIMU foundation model

model:
  type: "tartanimu_lora"
  pretrained_path: "models/tartanimu_pretrained.pt"  # 100+ hours pre-trained

  lora:
    rank: 8              # LoRA rank (small adaptation)
    alpha: 16            # Scaling factor
    target_modules: ["lstm", "attention"]  # Which layers to adapt
    dropout: 0.05

training:
  optimizer: "adamw"
  learning_rate: 1.0e-4   # Conservative fine-tuning (1e-4 << 1e-3 for training)
  weight_decay: 1.0e-5    # Smaller L2 for fine-tuning
  batch_size: 16          # Smaller batch; fine-tuning is data-efficient
  epochs: 50              # Fewer epochs needed
  gradient_clip: 0.5      # Tighter clipping for stability

  scheduler:
    type: "cosine_annealing"
    warmup_epochs: 5      # 10% of 50
    eta_min: 1.0e-6

  early_stopping:
    patience: 5           # Shorter patience (faster convergence)

data:
  window_length: 128

notes: |
  TartanIMU achieves 36% improvement over training from scratch.
  Only 1.1M trainable parameters (rest frozen).
  Real-time inference at 200 FPS (GPU/CPU).
```

---

## Part 3: Data Augmentation Implementation

```python
import torch
import numpy as np
from scipy.spatial.transform import Rotation

class IMUAugmentation:
    """Physically plausible augmentation for IMU sensor data."""

    def __init__(self, augmentation_prob=0.5):
        self.prob = augmentation_prob

    def random_rotation(self, omega, accel, max_angle_deg=10):
        """Apply random rotation in SO(3).

        Args:
            omega: (T, 3) gyroscope [rad/s]
            accel: (T, 3) accelerometer [m/s²]
            max_angle_deg: Maximum rotation angle in degrees

        Returns:
            omega_rot, accel_rot: Rotated signals
        """
        if np.random.rand() > self.prob:
            return omega, accel

        # Random axis (unit vector)
        axis = np.random.randn(3)
        axis /= np.linalg.norm(axis)

        # Random angle (degrees)
        angle_deg = np.random.uniform(-max_angle_deg, max_angle_deg)
        angle_rad = np.deg2rad(angle_deg)

        # SO(3) rotation matrix via axis-angle
        rot = Rotation.from_rotvec(angle_rad * axis).as_matrix()

        # Apply rotation to each time step
        omega_rot = (rot @ omega.T).T
        accel_rot = (rot @ accel.T).T

        return omega_rot, accel_rot

    def additive_noise(self, omega, accel, noise_fraction=0.001):
        """Add white Gaussian noise proportional to signal RMS.

        Args:
            noise_fraction: Noise std = noise_fraction × signal_rms
        """
        if np.random.rand() > self.prob:
            return omega, accel

        omega_std = np.std(omega, axis=0)
        accel_std = np.std(accel, axis=0)

        omega_noise = np.random.normal(0, noise_fraction * omega_std, omega.shape)
        accel_noise = np.random.normal(0, noise_fraction * accel_std, accel.shape)

        return omega + omega_noise, accel + accel_noise

    def random_scaling(self, bias, scale_factor=0.1):
        """Scale bias magnitude to simulate temperature drift.

        Args:
            bias: (3,) or (T, 3) bias vector
            scale_factor: Uniform scale factor ∈ [1-factor, 1+factor]
        """
        if np.random.rand() > self.prob:
            return bias

        scale = np.random.uniform(1 - scale_factor, 1 + scale_factor, size=3)
        return bias * scale

    def time_warp(self, sequence, warp_amount=0.15):
        """Dynamic time warping (elastic deformation).

        Locally compress/stretch sequence by random amount.
        """
        if np.random.rand() > self.prob:
            return sequence

        T = len(sequence)
        warp = np.random.uniform(1 - warp_amount, 1 + warp_amount)
        new_indices = np.linspace(0, T - 1, int(T * warp))
        new_indices = np.clip(new_indices, 0, T - 1)

        return sequence[new_indices.astype(int)]

    def augment_batch(self, omega_batch, accel_batch, bias_batch=None):
        """Apply random augmentations to a batch.

        Args:
            omega_batch: (B, T, 3) gyroscope
            accel_batch: (B, T, 3) accelerometer
            bias_batch: (B, 3) bias labels (optional)

        Returns:
            Augmented batch
        """
        B = len(omega_batch)
        omega_aug = omega_batch.copy()
        accel_aug = accel_batch.copy()
        bias_aug = bias_batch.copy() if bias_batch is not None else None

        for b in range(B):
            # Rotation + noise + scaling
            omega_aug[b], accel_aug[b] = self.random_rotation(
                omega_batch[b], accel_batch[b]
            )
            omega_aug[b], accel_aug[b] = self.additive_noise(
                omega_aug[b], accel_aug[b]
            )

            if bias_aug is not None:
                bias_aug[b] = self.random_scaling(bias_batch[b])

        return omega_aug, accel_aug, bias_aug


# Usage in data loader:
class IMUDataset(torch.utils.data.Dataset):
    def __init__(self, omega, accel, bias, augment=True):
        self.omega = omega
        self.accel = accel
        self.bias = bias
        self.augmenter = IMUAugmentation() if augment else None

    def __getitem__(self, idx):
        omega = self.omega[idx].astype(np.float32)
        accel = self.accel[idx].astype(np.float32)
        bias = self.bias[idx].astype(np.float32)

        if self.augmenter:
            omega, accel, bias = self.augmenter.augment_batch(
                omega[np.newaxis], accel[np.newaxis], bias[np.newaxis]
            )
            omega, accel, bias = omega[0], accel[0], bias[0]

        return torch.from_numpy(omega), \
               torch.from_numpy(accel), \
               torch.from_numpy(bias)
```

---

## Part 4: Input Normalization (Critical!)

```python
from sklearn.preprocessing import StandardScaler
import pickle
import numpy as np

class IMUNormalizer:
    """Standardize IMU data; save scaler for inference."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, X_train):
        """Fit scaler on training data only."""
        # Reshape if needed: (B, T, F) -> (B*T, F)
        if X_train.ndim == 3:
            B, T, F = X_train.shape
            X_flat = X_train.reshape(B * T, F)
        else:
            X_flat = X_train

        self.scaler.fit(X_flat)
        self.fitted = True

    def transform(self, X):
        """Apply normalization."""
        if X.ndim == 3:
            B, T, F = X.shape
            X_flat = X.reshape(B * T, F)
            X_norm = self.scaler.transform(X_flat)
            return X_norm.reshape(B, T, F)
        else:
            return self.scaler.transform(X)

    def inverse_transform(self, X_norm):
        """Restore to original scale (for interpretation)."""
        if X_norm.ndim == 3:
            B, T, F = X_norm.shape
            X_flat = X_norm.reshape(B * T, F)
            X = self.scaler.inverse_transform(X_flat)
            return X.reshape(B, T, F)
        else:
            return self.scaler.inverse_transform(X_norm)

    def save(self, path):
        """Persist scaler to disk."""
        with open(path, 'wb') as f:
            pickle.dump(self.scaler, f)

    def load(self, path):
        """Load scaler from disk."""
        with open(path, 'rb') as f:
            self.scaler = pickle.load(f)
        self.fitted = True


# Usage:
normalizer = IMUNormalizer()
normalizer.fit(X_train)  # Fit on training data only

X_train_norm = normalizer.transform(X_train)
X_val_norm = normalizer.transform(X_val)
X_test_norm = normalizer.transform(X_test)

normalizer.save('data/normalizer.pkl')  # Save for deployment
```

---

## Part 5: Layer Normalization for LSTM

```python
import torch
import torch.nn as nn

class LSTMWithLayerNorm(nn.Module):
    """LSTM with LayerNorm (NOT BatchNorm) between layers."""

    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layers
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(
                input_size if i == 0 else hidden_size,
                hidden_size,
                batch_first=True,
                dropout=dropout if i < num_layers - 1 else 0
            )
            for i in range(num_layers)
        ])

        # LayerNorm after each LSTM layer
        self.ln_layers = nn.ModuleList([
            nn.LayerNorm(hidden_size)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None):
        """
        Args:
            x: (B, T, input_size)

        Returns:
            out: (B, T, hidden_size)
            hidden: tuple of (h, c)
        """
        for layer_idx in range(self.num_layers):
            x, hidden = self.lstm_layers[layer_idx](x, None)
            x = self.ln_layers[layer_idx](x)  # LayerNorm after LSTM
            x = self.dropout(x)

        return x, hidden


# Comparison: LayerNorm vs. BatchNorm

class LSTMWithBatchNorm(nn.Module):
    """NOT RECOMMENDED for RNNs."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # BatchNorm1d expects (N, C, L) but LSTM gives (N, L, C)
        lstm_out = lstm_out.transpose(1, 2)
        bn_out = self.bn(lstm_out)  # Normalizes across batch (UNSTABLE for RNN)
        return bn_out.transpose(1, 2)
```

---

## Part 6: Monitoring & Diagnostics

```python
class TrainingMonitor:
    """Log training metrics for debugging."""

    def __init__(self, log_file='training.log'):
        self.log_file = log_file
        self.history = {
            'epoch': [],
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
            'grad_norm': [],
            'best_val_loss': []
        }

    def log(self, epoch, train_loss, val_loss, lr, grad_norm=None):
        """Record metrics for this epoch."""
        self.history['epoch'].append(epoch)
        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        self.history['learning_rate'].append(lr)
        if grad_norm is not None:
            self.history['grad_norm'].append(grad_norm)

        if len(self.history['val_loss']) == 1:
            best = val_loss
        else:
            best = min(self.history['best_val_loss'][-1], val_loss)
        self.history['best_val_loss'].append(best)

    def save(self):
        """Save to CSV for analysis."""
        import pandas as pd
        df = pd.DataFrame(self.history)
        df.to_csv(self.log_file, index=False)

    def plot(self, figsize=(12, 4)):
        """Visualize training progress."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Loss curves
        axes[0].plot(self.history['epoch'], self.history['train_loss'], 'o-', label='Train')
        axes[0].plot(self.history['epoch'], self.history['val_loss'], 's-', label='Val')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].set_yscale('log')
        axes[0].legend()
        axes[0].grid(True)

        # Learning rate curve
        axes[1].plot(self.history['epoch'], self.history['learning_rate'], 'g-')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_yscale('log')
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=100)
        print("Saved training_curves.png")


# Usage:
monitor = TrainingMonitor()
for epoch in range(num_epochs):
    train_loss = train_epoch(...)
    val_loss = validate(...)
    current_lr = optimizer.param_groups[0]['lr']

    monitor.log(epoch, train_loss, val_loss, current_lr)

monitor.save()
monitor.plot()
```

---

## Part 7: Gradient Diagnostics (Before Setting Clipping Threshold)

```python
def analyze_gradient_norms(model, train_loader, device, num_batches=100):
    """Estimate appropriate gradient clipping threshold."""

    model.train()
    grad_norms = []

    for i, (X, y) in enumerate(train_loader):
        if i >= num_batches:
            break

        X, y = X.to(device), y.to(device)

        # Forward + backward
        y_pred = model(X)
        loss = nn.MSELoss()(y_pred, y)
        loss.backward()

        # Measure gradient norm before clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=float('inf')
        )
        grad_norms.append(grad_norm.item())

    grad_norms = np.array(grad_norms)

    print("\n=== Gradient Norm Analysis ===")
    print(f"Mean:       {grad_norms.mean():.4f}")
    print(f"Median:     {np.median(grad_norms):.4f}")
    print(f"Std:        {grad_norms.std():.4f}")
    print(f"Min:        {grad_norms.min():.4f}")
    print(f"Max:        {grad_norms.max():.4f}")
    print(f"95th %ile:  {np.percentile(grad_norms, 95):.4f}")
    print(f"99th %ile:  {np.percentile(grad_norms, 99):.4f}")

    recommended_threshold = 2 * np.percentile(grad_norms, 95)
    print(f"\n✓ Recommended clip threshold: {recommended_threshold:.2f}")
    print(f"  (2 × 95th percentile)")

    return grad_norms
```

---

## Quick Start Template

```python
# Minimal working example for your project

import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from imu_training import IMUTrainingPipeline
from imu_augmentation import IMUAugmentation
from imu_normalization import IMUNormalizer

# Load data
X_train = np.load('data/train_imu.npz')['omega']  # (N, T, 3)
y_train = np.load('data/train_imu.npz')['bias']   # (N, 3)

# Normalize
normalizer = IMUNormalizer()
normalizer.fit(X_train)
X_train = normalizer.transform(X_train)
normalizer.save('models/normalizer.pkl')

# Create model
from mems_ai_calibration.models.lstm import BiasLSTM
model = BiasLSTM(input_size=3, hidden_size=64, num_layers=2)

# Train
pipeline = IMUTrainingPipeline(model, device='cuda')
train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

history = pipeline.train(train_loader, None)  # No validation for minimal example

# Save
torch.save(model.state_dict(), 'models/best_model.pt')
```

---

## References (Validation Sources)

- **PyTorch Optimization**: https://pytorch.org/docs/stable/optim.html
- **Learning Rate Scheduling**: https://d2l.ai/chapter_optimization/lr-scheduler.html
- **Gradient Clipping for RNNs**: https://neptune.ai/blog/understanding-gradient-clipping-and-how-it-can-fix-exploding-gradients-problem
- **LSTM Best Practices**: https://machinelearningmastery.com/lstm-hyperparameter-tuning-guide-with-python/
- **TartanIMU (CVPR 2025)**: https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_CVPR_2025_paper.pdf

---

**Last Updated**: 2026-02-07
**Version**: 1.0 (Production-ready)
