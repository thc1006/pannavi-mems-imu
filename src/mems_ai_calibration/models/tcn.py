"""Temporal Convolutional Network (TCN) for gyro bias prediction.

Based on Bai et al. 2018 "An Empirical Evaluation of Generic Convolutional
and Recurrent Networks for Sequence Modeling" (arXiv:1803.01271).

Architecture:
- Dilated causal/non-causal convolutions with exponentially growing dilation
- Residual blocks with WeightNorm and SpatialDropout
- Receptive field grows exponentially with depth
- Attention/mean/last pooling for sequence-to-one mapping

Input:  (batch, seq_len, input_dim)
Output: (batch, output_dim)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from .lstm import AttentionPooling


@dataclass
class TCNConfig:
    """Configuration for BiasTCN model.

    Attributes:
        input_dim: Number of input features (default 18 for IMU features).
        output_dim: Number of output values (default 3 for 3-axis gyro bias).
        num_channels: Output channels per residual block. Length = number of blocks.
            Default [32, 64, 64, 128, 128] gives 5 blocks with RF=125 @ k=3.
        kernel_size: Temporal convolution kernel size (default 3).
        dropout: Spatial dropout rate (drops entire channels).
        causal: If True, use causal convolutions (no future info). False = non-causal.
        pooling: Temporal pooling method: "last" | "attention" | "mean".
        attention_dim: Hidden dim for attention pooling MLP.
    """

    input_dim: int = 18
    output_dim: int = 3
    num_channels: list[int] = field(
        default_factory=lambda: [32, 64, 64, 128, 128]
    )
    kernel_size: int = 3
    dropout: float = 0.2
    causal: bool = False
    pooling: str = "attention"
    attention_dim: int = 64


class SpatialDropout1d(nn.Module):
    """Drop entire channels (feature maps) for temporal conv regularization.

    Unlike standard dropout which zeros individual elements, spatial dropout
    zeros entire channels across all timesteps. This is critical for TCN
    because adjacent timesteps in the same channel are highly correlated.

    Input:  (batch, channels, seq_len)
    Output: (batch, channels, seq_len)
    """

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0:
            return x
        # Create per-channel mask: (batch, channels, 1)
        mask = x.new_ones(x.size(0), x.size(1), 1)
        mask = F.dropout(mask, p=self.p, training=True)
        return x * mask


class TemporalBlock(nn.Module):
    """Single TCN residual block with two dilated convolution layers.

    Structure:
        Conv1d → WeightNorm → ReLU → SpatialDropout →
        Conv1d → WeightNorm → ReLU → SpatialDropout →
        + Residual (1x1 conv if channel dims change)

    Args:
        in_channels: Input channel dimension.
        out_channels: Output channel dimension.
        kernel_size: Convolution kernel size.
        dilation: Dilation factor for this block.
        dropout: Spatial dropout probability.
        causal: If True, use causal (left-only) padding.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        causal: bool,
    ):
        super().__init__()
        self.causal = causal

        if causal:
            # Causal: pad left only, then chop extra right elements
            self.pad1 = (kernel_size - 1) * dilation
            self.pad2 = (kernel_size - 1) * dilation
            self.conv1 = weight_norm(
                nn.Conv1d(
                    in_channels, out_channels, kernel_size,
                    padding=self.pad1, dilation=dilation,
                )
            )
            self.conv2 = weight_norm(
                nn.Conv1d(
                    out_channels, out_channels, kernel_size,
                    padding=self.pad2, dilation=dilation,
                )
            )
        else:
            # Non-causal: symmetric padding (exact for k=3 since (k-1)*d is even)
            padding = (kernel_size - 1) * dilation // 2
            self.pad1 = 0
            self.pad2 = 0
            self.conv1 = weight_norm(
                nn.Conv1d(
                    in_channels, out_channels, kernel_size,
                    padding=padding, dilation=dilation,
                )
            )
            self.conv2 = weight_norm(
                nn.Conv1d(
                    out_channels, out_channels, kernel_size,
                    padding=padding, dilation=dilation,
                )
            )

        self.drop1 = SpatialDropout1d(dropout)
        self.drop2 = SpatialDropout1d(dropout)

        # 1x1 residual projection if channel dimensions differ
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, channels, seq_len)

        Returns:
            (batch, out_channels, seq_len)
        """
        seq_len = x.size(2)

        out = self.conv1(x)
        if self.causal and self.pad1 > 0:
            out = out[:, :, :seq_len]
        out = self.relu(out)
        out = self.drop1(out)

        out = self.conv2(out)
        if self.causal and self.pad2 > 0:
            out = out[:, :, :seq_len]
        out = self.relu(out)
        out = self.drop2(out)

        # Residual connection
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class BiasTCN(nn.Module):
    """TCN model for gyro bias prediction.

    Processes IMU feature sequences through stacked dilated convolution blocks
    with exponentially growing receptive field, then pools and projects to
    3-axis bias output.

    Architecture:
        Input: (batch, seq_len, input_dim)
        → transpose to (batch, input_dim, seq_len)
        → TemporalBlock(input_dim → ch[0], d=1)
        → TemporalBlock(ch[0] → ch[1], d=2)
        → ...
        → TemporalBlock(ch[L-2] → ch[L-1], d=2^(L-1))
        → transpose to (batch, seq_len, ch[-1])
        → Pooling (attention / mean / last)
        → Linear(ch[-1] → output_dim)
        Output: (batch, output_dim)
    """

    def __init__(self, cfg: TCNConfig):
        super().__init__()
        self.cfg = cfg

        # Build temporal blocks with exponentially growing dilation
        blocks: list[nn.Module] = []
        num_channels = cfg.num_channels
        for i in range(len(num_channels)):
            in_ch = cfg.input_dim if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            dilation = 2**i
            blocks.append(
                TemporalBlock(
                    in_ch, out_ch, cfg.kernel_size, dilation,
                    cfg.dropout, cfg.causal,
                )
            )
        self.network = nn.Sequential(*blocks)

        # Pooling
        final_ch = num_channels[-1]
        if cfg.pooling == "attention":
            self.pool = AttentionPooling(final_ch, cfg.attention_dim)
        else:
            self.pool = None  # "last" or "mean" handled in forward

        # Output projection
        self.fc = nn.Linear(final_ch, cfg.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, input_dim) sequence of IMU features.

        Returns:
            (batch, output_dim) bias predictions.
        """
        # Conv1d expects (batch, channels, seq_len)
        h = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        h = self.network(h)  # (batch, final_ch, seq_len)
        h = h.transpose(1, 2)  # (batch, seq_len, final_ch)

        # Temporal pooling
        if self.cfg.pooling == "attention":
            pooled = self.pool(h)  # (batch, final_ch)
        elif self.cfg.pooling == "mean":
            pooled = h.mean(dim=1)  # (batch, final_ch)
        else:  # "last"
            pooled = h[:, -1, :]  # (batch, final_ch)

        return self.fc(pooled)

    @staticmethod
    def receptive_field(num_levels: int, kernel_size: int) -> int:
        """Compute the receptive field size in timesteps.

        Each block has 2 conv layers with the same dilation.
        RF = 1 + 2 * (k-1) * sum(2^i for i in range(L))
           = 1 + 2 * (k-1) * (2^L - 1)

        For default config (L=5, k=3): RF = 1 + 4 * 31 = 125 timesteps.
        At 200 Hz this covers 0.625 seconds.
        """
        return 1 + 2 * (kernel_size - 1) * (2**num_levels - 1)


def build_tcn(cfg: TCNConfig) -> nn.Module:
    """Build a BiasTCN model.

    Args:
        cfg: TCN configuration.

    Returns:
        BiasTCN module.
    """
    return BiasTCN(cfg)
