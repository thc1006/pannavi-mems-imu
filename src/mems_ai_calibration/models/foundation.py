"""Foundation model for IMU bias prediction.

TartanIMU-inspired Transformer encoder operating on raw 6-dim IMU data.
Designed for self-supervised pretraining (Masked IMU Modeling) followed
by supervised fine-tuning with optional LoRA.

Key design choices:
- Raw 6-dim input (3 gyro + 3 accel) to maximize pretraining generality
- PyTorch SDPA (not Flash Attention — unsupported on DGX Spark sm_121)
- Learnable positional encoding for variable-length sequences
- [CLS] token pooling for sequence-to-one mapping

Architecture:
    Input: (batch, seq_len, 6) raw IMU
    → Linear(6 → d_model) patch embedding
    → [CLS] token prepended
    → Learnable positional encoding
    → N × TransformerEncoderLayer (SDPA, LayerNorm, FFN)
    → [CLS] token output
    → Linear(d_model → output_dim)
    Output: (batch, output_dim)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class FoundationConfig:
    """Configuration for IMUTransformerEncoder.

    Attributes:
        input_dim: Raw input dimension (default 6: 3 gyro + 3 accel).
        d_model: Transformer hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer encoder layers.
        d_ff: Feedforward dimension (default 4 * d_model).
        dropout: Dropout rate.
        max_seq_len: Maximum sequence length for positional encoding.
        output_dim: Output dimension (3 for gyro bias).
        use_cls_token: Use [CLS] token pooling (vs mean pooling).
    """

    input_dim: int = 6
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 0  # 0 = 4 * d_model
    dropout: float = 0.1
    max_seq_len: int = 1024
    output_dim: int = 3
    use_cls_token: bool = True


class IMUTransformerEncoder(nn.Module):
    """Transformer encoder for raw IMU sequences.

    Designed for:
    1. Self-supervised pretraining: Masked IMU Modeling (predict masked timesteps)
    2. Supervised fine-tuning: gyro bias prediction from sequences

    The model processes raw 6-dim IMU data (no hand-crafted features) to
    learn general IMU representations that transfer across sensors and tasks.
    """

    def __init__(self, cfg: FoundationConfig):
        super().__init__()
        self.cfg = cfg
        d_ff = cfg.d_ff if cfg.d_ff > 0 else 4 * cfg.d_model

        # Patch embedding: raw IMU → d_model
        self.input_proj = nn.Linear(cfg.input_dim, cfg.d_model)

        # [CLS] token
        if cfg.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        else:
            self.cls_token = None

        # Learnable positional encoding
        self.pos_embed = nn.Parameter(
            torch.randn(1, cfg.max_seq_len + 1, cfg.d_model) * 0.02
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm (more stable for training)
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.n_layers,
            enable_nested_tensor=False,  # Avoid nested tensor issues on aarch64
        )

        self.norm = nn.LayerNorm(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

        # Output head (for fine-tuning; replaced during pretraining)
        self.head = nn.Linear(cfg.d_model, cfg.output_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with small values for stability.

        Skips pos_embed and cls_token which use their own N(0, 0.02)
        initialization (following ViT/BERT convention).
        """
        for name, p in self.named_parameters():
            if name in ("pos_embed", "cls_token"):
                continue  # keep N(0, 0.02) initialization
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self, x: torch.Tensor, return_features: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, input_dim) raw IMU data.
            return_features: If True, return d_model features instead of predictions.

        Returns:
            If return_features: (batch, d_model) feature vectors.
            Otherwise: (batch, output_dim) bias predictions.
        """
        B, T, _ = x.shape

        # Project to d_model
        h = self.input_proj(x)  # (B, T, d_model)

        # Prepend [CLS] token
        if self.cls_token is not None:
            cls = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
            h = torch.cat([cls, h], dim=1)  # (B, T+1, d_model)

        # Add positional encoding
        seq_len = h.size(1)
        if seq_len > self.pos_embed.size(1):
            raise ValueError(
                f"Input sequence length {T} (+ CLS token) = {seq_len} exceeds "
                f"max_seq_len={self.cfg.max_seq_len}. "
                f"Increase transformer_max_seq_len in config."
            )
        h = h + self.pos_embed[:, :seq_len, :]

        h = self.dropout(h)

        # Transformer encoder
        h = self.encoder(h)  # (B, T+1, d_model)

        # Pool: [CLS] token or mean
        if self.cls_token is not None:
            features = self.norm(h[:, 0, :])  # (B, d_model)
        else:
            features = self.norm(h.mean(dim=1))  # (B, d_model)

        if return_features:
            return features

        return self.head(features)  # (B, output_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode without head — useful for feature extraction."""
        return self.forward(x, return_features=True)


def build_foundation(cfg: FoundationConfig) -> IMUTransformerEncoder:
    """Build an IMUTransformerEncoder model.

    Args:
        cfg: Foundation model configuration.

    Returns:
        IMUTransformerEncoder module.
    """
    return IMUTransformerEncoder(cfg)
