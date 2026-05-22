# Implementation Guide: From Research to Code
## TCN, Mamba/SSM, and Transformer for IMU Tasks

**Date**: 2026-02-07
**Target**: Implement architectures from research findings
**Scope**: Code templates for Phase 2 model experiments

---

## Part 1: TCN Implementation for IMU

### 1.1 Temporal Convolutional Network (TCN) Architecture

```python
import torch
import torch.nn as nn
from typing import List

class TemporalConvBlock(nn.Module):
    """Single TCN residual block with dilated causal convolution."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int, dropout: float = 0.5):
        super().__init__()

        # Causal padding: ensure no information leak from future
        # padding = (kernel_size - 1) * dilation
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            dilation=dilation,
            padding=padding,  # Left-padded for causal
            padding_mode='constant'
        )
        # Remove padding from right side to make truly causal
        self.conv1 = nn.utils.parametrizations.weight_norm(self.conv1)
        self.crop = padding  # Crop rightmost samples

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            dilation=dilation,
            padding=padding,
            padding_mode='constant'
        )
        self.conv2 = nn.utils.parametrizations.weight_norm(self.conv2)

        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

        self.init_weights()

    def init_weights(self):
        """Initialize weights with variance scaling."""
        for layer in [self.conv1, self.conv2]:
            nn.init.kaiming_uniform_(layer.weight, a=0.01)

    def forward(self, x):
        # x: (batch, channels, time)

        # First convolution
        y = self.conv1(x)
        if self.crop > 0:
            y = y[:, :, :-self.crop]  # Remove right-padded zeros
        y = self.relu(y)
        y = self.dropout(y)

        # Second convolution
        y = self.conv2(y)
        if self.crop > 0:
            y = y[:, :, :-self.crop]
        y = self.dropout(y)

        # Residual connection
        if self.downsample is not None:
            x = self.downsample(x)

        # Match lengths
        if x.shape[-1] != y.shape[-1]:
            x = x[:, :, :y.shape[-1]]

        return self.relu(x + y)


class TemporalConvolutionalNetwork(nn.Module):
    """TCN for IMU time-series (gyroscope bias prediction)."""

    def __init__(self, input_dim: int, output_dim: int,
                 n_channels: List[int] = [64, 64, 64],
                 kernel_size: int = 3, dropout: float = 0.5):
        """
        Args:
            input_dim: Number of input channels (e.g., 18 for feature dim)
            output_dim: Number of output classes/values (e.g., 3 for bias in 3D)
            n_channels: Number of channels in each TCN layer
            kernel_size: Kernel size for convolutions (typically 3-5)
            dropout: Dropout rate

        Receptive field grows exponentially with dilation:
        RF = 1 + kernel_size * sum(dilations)

        Example: 3 layers with dilations [1,2,4], kernel=3
        RF = 1 + 3*(1+2+4) = 22 time steps
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.kernel_size = kernel_size

        # Build TCN layers with exponentially increasing dilation
        layers = []
        for i in range(len(n_channels)):
            in_ch = input_dim if i == 0 else n_channels[i - 1]
            out_ch = n_channels[i]
            dilation = 2 ** i  # Exponential: 1, 2, 4, 8, ...

            layers.append(TemporalConvBlock(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                dilation=dilation,
                dropout=dropout
            ))

        self.tcn_layers = nn.Sequential(*layers)

        # Output projection: average pool + linear
        self.avg_pool = nn.AdaptiveAvgPool1d(1)  # Global average pooling
        self.fc = nn.Linear(n_channels[-1], output_dim)

    def forward(self, x):
        # x: (batch, input_dim, time_steps)

        # TCN processing
        y = self.tcn_layers(x)  # (batch, n_channels[-1], time_steps)

        # Global average pooling
        y = self.avg_pool(y)  # (batch, n_channels[-1], 1)
        y = y.squeeze(-1)     # (batch, n_channels[-1])

        # Output projection
        out = self.fc(y)      # (batch, output_dim)

        return out


# Usage example
if __name__ == "__main__":
    batch_size, input_dim, seq_len = 32, 18, 100
    output_dim = 3  # 3D bias

    model = TemporalConvolutionalNetwork(
        input_dim=input_dim,
        output_dim=output_dim,
        n_channels=[64, 64, 64],
        kernel_size=3,
        dropout=0.5
    )

    x = torch.randn(batch_size, input_dim, seq_len)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    # Expected: ~200K parameters
```

### 1.2 TCN Configuration for IMU (config example)

```yaml
# configs/tcn.yaml
model:
  type: tcn
  input_dim: 18  # Feature dimension
  output_dim: 3  # 3D bias
  n_channels: [64, 64, 64]  # 3 TCN layers
  kernel_size: 3
  dropout: 0.5

# Receptive field calculation:
# RF = 1 + kernel_size * sum(dilations [1,2,4])
# RF = 1 + 3 * 7 = 22 time steps
# At 100 Hz IMU: 22/100 = 0.22 seconds of context

training:
  learning_rate: 0.001
  batch_size: 32
  epochs: 100
  optimizer: adam
  loss: mse

data:
  input_window_size: 100  # 1 second at 100 Hz
  overlap: 0.5  # 50% overlap for sliding window
  normalize: true
```

---

## Part 2: Mamba/SSM Implementation

### 2.1 Selective State Space Model (Mamba) - Simplified

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MambaBlock(nn.Module):
    """Simplified Mamba block for IMU (based on Mamba architecture)."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2):
        """
        Mamba block for time-series.

        Args:
            d_model: Model dimension (e.g., 64)
            d_state: State space dimension (e.g., 16)
            d_conv: Convolution kernel size (e.g., 4)
            expand: Expansion factor for intermediate dimension
        """
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand

        d_inner = expand * d_model

        # Input projection: x -> expanded dimension
        self.in_proj = nn.Linear(d_model, 2 * d_inner)

        # 1D convolution (causal)
        self.conv = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,  # Causal padding
            groups=d_inner  # Depthwise
        )

        # State space parameters (A, B, C matrices)
        self.A = nn.Parameter(torch.ones(d_inner, d_state))
        self.B_proj = nn.Linear(d_inner, d_state)
        self.C_proj = nn.Linear(d_inner, d_state)
        self.D = nn.Parameter(torch.ones(d_inner))

        # Output projection
        self.out_proj = nn.Linear(d_inner, d_model)

        # Layer norm
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)

        # Residual connection
        residual = x

        # Input projection and split into two paths
        x_proj = self.in_proj(x)  # (batch, seq_len, 2*d_inner)
        x, gate = x_proj.chunk(2, dim=-1)  # Each (batch, seq_len, d_inner)

        # Causal convolution
        x_conv = self.conv(x.transpose(1, 2))  # (batch, d_inner, seq_len)
        x_conv = x_conv[:, :, :x.shape[1]]  # Remove padding
        x = x_conv.transpose(1, 2)  # (batch, seq_len, d_inner)

        # Gating
        x = x * F.silu(gate)  # SiLU activation

        # State space matrices (simplified: skip selective behavior for clarity)
        # In full Mamba, A, B, C are computed dynamically based on input
        # Here we use learned parameters for simplicity
        B = self.B_proj(x)  # (batch, seq_len, d_state)
        C = self.C_proj(x)  # (batch, seq_len, d_state)

        # Simple SSM step (could be replaced with full scan/parallel algorithm)
        # y = C @ (A * h + B * x)
        # For now, use simplified version: apply A as learned transformation
        A_expanded = torch.diag_embed(torch.sigmoid(self.A.T))  # Soft bound A
        y = torch.matmul(x, A_expanded) + x  # Simplified: residual SSM

        # Output projection
        out = self.out_proj(x)

        # Residual connection
        out = out + residual

        # Normalize
        out = self.norm(out)

        return out


class Mamba(nn.Module):
    """Mamba model for IMU time-series."""

    def __init__(self, input_dim: int, output_dim: int, d_model: int = 64,
                 n_layers: int = 2, d_state: int = 16):
        """
        Args:
            input_dim: Input feature dimension
            output_dim: Output dimension (e.g., 3 for 3D bias)
            d_model: Hidden dimension
            n_layers: Number of Mamba blocks
            d_state: State space dimension
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model

        # Input projection
        self.embed = nn.Linear(input_dim, d_model)

        # Stack of Mamba blocks
        self.layers = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state)
            for _ in range(n_layers)
        ])

        # Output projection
        self.head = nn.Linear(d_model, output_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)

        # Embed input
        x = self.embed(x)  # (batch, seq_len, d_model)

        # Apply Mamba layers
        for layer in self.layers:
            x = layer(x)

        # Global average pooling
        x = x.mean(dim=1)  # (batch, d_model)

        # Output projection
        out = self.head(x)  # (batch, output_dim)

        return out


# Usage
if __name__ == "__main__":
    batch_size, seq_len, input_dim = 32, 100, 18
    output_dim = 3

    model = Mamba(
        input_dim=input_dim,
        output_dim=output_dim,
        d_model=64,
        n_layers=2,
        d_state=16
    )

    x = torch.randn(batch_size, seq_len, input_dim)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    # Expected: ~100K parameters
```

**Note**: This is a simplified Mamba implementation. The full Mamba architecture includes:
- Selective state matrices (A, B, C computed dynamically)
- Parallel scan algorithm for linear-time inference
- Hardware-aware implementation on CUDA

For production, use [mamba-ssm](https://github.com/state-spaces/mamba) library.

---

## Part 3: Transformer Implementation for IMU

### 3.1 Transformer-based IMU Bias Predictor

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer (sinusoidal)."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, :x.shape[1], :]


class TransformerIMU(nn.Module):
    """Transformer model for IMU bias prediction."""

    def __init__(self, input_dim: int, output_dim: int, d_model: int = 64,
                 nhead: int = 8, num_layers: int = 2, dim_feedforward: int = 256,
                 dropout: float = 0.1):
        """
        Args:
            input_dim: Input feature dimension
            output_dim: Output dimension (3 for 3D bias)
            d_model: Transformer hidden dimension
            nhead: Number of attention heads
            num_layers: Number of Transformer layers
            dim_feedforward: Feedforward network dimension
            dropout: Dropout rate
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model

        # Input projection
        self.embed = nn.Linear(input_dim, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Output projection: global average pooling + linear
        self.head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, output_dim)
        )

    def forward(self, x, src_mask=None):
        # x: (batch, seq_len, input_dim)

        # Embed
        x = self.embed(x)  # (batch, seq_len, d_model)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Transformer encoding
        x = self.transformer_encoder(x, src_mask=src_mask)  # (batch, seq_len, d_model)

        # Global average pooling
        x = x.mean(dim=1)  # (batch, d_model)

        # Output projection
        out = self.head(x)  # (batch, output_dim)

        return out


# Usage
if __name__ == "__main__":
    batch_size, seq_len, input_dim = 32, 100, 18
    output_dim = 3

    model = TransformerIMU(
        input_dim=input_dim,
        output_dim=output_dim,
        d_model=64,
        nhead=8,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1
    )

    x = torch.randn(batch_size, seq_len, input_dim)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    # Expected: ~150K parameters
```

---

## Part 4: Training Harness

### 4.1 Unified Training Loop

```python
import torch
import torch.nn as nn
from torch.optim import Adam, lr_scheduler
from typing import Dict, Tuple

class IMUModelTrainer:
    """Unified trainer for MLP, TCN, Mamba, Transformer."""

    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model.to(device)
        self.device = device
        self.loss_fn = nn.MSELoss()

    def train_epoch(self, train_loader, optimizer, epoch: int) -> float:
        """Single training epoch."""
        self.model.train()
        total_loss = 0.0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(self.device), y.to(self.device)

            # Forward pass
            optimizer.zero_grad()
            out = self.model(x)
            loss = self.loss_fn(out, y)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch {epoch} | Batch {batch_idx+1} | Loss: {loss.item():.6f}")

        return total_loss / len(train_loader)

    def evaluate(self, val_loader) -> Tuple[float, float]:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = self.model(x)
                loss = self.loss_fn(out, y)
                total_loss += loss.item()

        return total_loss / len(val_loader)

    def train(self, train_loader, val_loader, num_epochs: int,
              learning_rate: float = 1e-3) -> Dict:
        """Full training loop."""

        optimizer = Adam(self.model.parameters(), lr=learning_rate)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

        history = {
            'train_loss': [],
            'val_loss': []
        }

        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader, optimizer, epoch)
            val_loss = self.evaluate(val_loader)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)

            scheduler.step()

            print(f"\nEpoch {epoch}: Train Loss {train_loss:.6f} | Val Loss {val_loss:.6f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_model.pt')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping after {epoch} epochs")
                    break

        return history
```

---

## Part 5: Integration into Project

### 5.1 Update `src/mems_ai_calibration/models/tcn.py`

```python
# models/tcn.py
from typing import List
import torch
import torch.nn as nn

class BiasTCN(nn.Module):
    """TCN for gyroscope bias prediction."""

    def __init__(self, input_dim: int, output_dim: int = 3,
                 channels: List[int] = None, kernel_size: int = 3,
                 dropout: float = 0.5):
        super().__init__()

        if channels is None:
            channels = [64, 64, 64]

        # ... implementation from Part 1 ...
```

### 5.2 Update Training Config

```yaml
# configs/tcn_lstm_comparison.yaml
models:
  mlp:
    type: mlp
    hidden_dims: [64, 64]
    dropout: 0.5

  lstm:
    type: lstm
    hidden_size: 64
    num_layers: 2
    dropout: 0.5

  tcn:
    type: tcn
    channels: [64, 64, 64]
    kernel_size: 3
    dropout: 0.5

  transformer:
    type: transformer
    d_model: 64
    nhead: 8
    num_layers: 2
    dim_feedforward: 256
    dropout: 0.1

training:
  batch_size: 32
  learning_rate: 0.001
  epochs: 100
  early_stopping_patience: 15
  seed: 123

data:
  dataset: synthetic
  window_size: 100
  feature_dim: 18
  normalize: true
```

---

## Part 6: Benchmarking Template

### 6.1 Comparison Script

```python
# scripts/benchmark_architectures.py
import torch
import time
from models.mlp import BiasMLP
from models.lstm import BiasLSTM
from models.tcn import BiasTCN
from models.transformer import TransformerIMU

def benchmark_model(model, x, num_runs=100):
    """Measure inference latency."""
    model.eval()

    with torch.no_grad():
        # Warmup
        for _ in range(10):
            _ = model(x)

        # Measure
        start = time.time()
        for _ in range(num_runs):
            _ = model(x)
        elapsed = time.time() - start

    latency_ms = (elapsed / num_runs) * 1000
    params = sum(p.numel() for p in model.parameters())

    return {
        'latency_ms': latency_ms,
        'params': params,
        'model_size_mb': params * 4 / (1024 * 1024)  # Assume float32
    }

# Benchmark all models
if __name__ == "__main__":
    batch_size, seq_len, input_dim = 1, 100, 18
    output_dim = 3
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    models = {
        'MLP': BiasMLP(input_dim, output_dim, hidden_dims=[64, 64]),
        'LSTM': BiasLSTM(input_dim, output_dim, hidden_size=64, num_layers=2),
        'TCN': BiasTCN(input_dim, output_dim),
        'Transformer': TransformerIMU(input_dim, output_dim)
    }

    x = torch.randn(batch_size, seq_len, input_dim).to(device)

    print("Architecture Benchmark (batch_size=1)")
    print("=" * 60)
    print(f"{'Model':<15} {'Latency (ms)':<15} {'Parameters':<15} {'Size (MB)':<10}")
    print("-" * 60)

    for name, model in models.items():
        model = model.to(device)
        metrics = benchmark_model(model, x)
        print(f"{name:<15} {metrics['latency_ms']:<15.3f} {metrics['params']:<15} {metrics['model_size_mb']:<10.2f}")
```

---

## Part 7: Decision Matrix for Implementation

| Architecture | Priority | Complexity | Benefit | Timeline |
|--------------|----------|-----------|---------|----------|
| TCN | High | Medium | 2-5% improvement, fast training | 1 week |
| LSTM | Baseline | Low | 1-2% improvement, proven | 0 days (exists) |
| Mamba | Medium | High | 8-15% (if data supports), linear-time | 2 weeks |
| Transformer | Medium | High | Multi-head attention, modality fusion | 2 weeks |
| Foundation Model | Low (Phase 3) | Very High | 36% improvement, requires real data | 4 weeks |

---

## References

- [Keras TCN Implementation](https://github.com/philipperemy/keras-tcn)
- [Mamba: Linear-Time Sequence Modeling](https://arxiv.org/abs/2312.00752)
- [PyTorch Transformer Documentation](https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html)
- [TinyGC-Net Implementation](https://arxiv.org/abs/2403.02618)

