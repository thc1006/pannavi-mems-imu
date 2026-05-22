from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LSTMConfig:
    input_dim: int = 18
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    output_dim: int = 3
    # --- v2 enhancements (defaults = v1 off) ---
    use_layer_norm: bool = False
    use_residual: bool = False
    pooling: str = "last"  # "last" | "attention" | "mean"
    attention_dim: int = 64
    input_dropout: float = 0.0


class AttentionPooling(nn.Module):
    """Soft attention pooling over temporal dimension.

    Computes attention weights via a two-layer MLP and returns weighted sum.

    Input:  (batch, seq_len, hidden_size)
    Output: (batch, hidden_size)
    """

    def __init__(self, hidden_size: int, attention_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, hidden_size)
        scores = self.attn(x)  # (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1)  # (batch, seq_len, 1)
        # Store for inspection
        self._last_weights = weights.detach()
        return (weights * x).sum(dim=1)  # (batch, hidden_size)


class BiasLSTM(nn.Module):
    """LSTM model for gyro bias prediction.

    v2 enhancements (all optional, off by default for backward compat):
    - LayerNorm after LSTM output (Ba et al. 2016)
    - Residual connection from input to hidden
    - Attention / mean pooling (replaces last-timestep)
    - Input dropout before LSTM

    Takes sequences of features and outputs bias predictions.
    """

    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg

        # Optional input dropout
        self.input_drop = nn.Dropout(cfg.input_dropout) if cfg.input_dropout > 0 else nn.Identity()

        # Core LSTM
        lstm_dropout = cfg.dropout if cfg.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=cfg.input_dim,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )

        # Optional LayerNorm (applied per-timestep)
        self.layer_norm = nn.LayerNorm(cfg.hidden_size) if cfg.use_layer_norm else nn.Identity()

        # Optional residual projection (input_dim -> hidden_size)
        if cfg.use_residual:
            self.residual_proj = nn.Linear(cfg.input_dim, cfg.hidden_size)
        else:
            self.residual_proj = None

        # Pooling
        if cfg.pooling == "attention":
            self.pool = AttentionPooling(cfg.hidden_size, cfg.attention_dim)
        else:
            self.pool = None  # "last" or "mean" handled in forward

        # Output dropout + projection
        self.output_drop = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.hidden_size, cfg.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, input_dim) sequence of features

        Returns:
            (batch, output_dim) bias predictions
        """
        # Input dropout
        h = self.input_drop(x)

        # LSTM
        lstm_out, _ = self.lstm(h)  # (batch, seq_len, hidden_size)

        # LayerNorm (per-timestep, applied to all positions)
        lstm_out = self.layer_norm(lstm_out)

        # Residual connection
        if self.residual_proj is not None:
            lstm_out = lstm_out + self.residual_proj(x)

        # Pooling
        if self.cfg.pooling == "attention":
            pooled = self.pool(lstm_out)  # (batch, hidden_size)
        elif self.cfg.pooling == "mean":
            pooled = lstm_out.mean(dim=1)  # (batch, hidden_size)
        else:  # "last"
            pooled = lstm_out[:, -1, :]  # (batch, hidden_size)

        # Output dropout + projection
        pooled = self.output_drop(pooled)
        return self.fc(pooled)


def build_lstm(cfg: LSTMConfig) -> nn.Module:
    """Build a BiasLSTM model.

    Architecture (v2):
    - [optional] Input Dropout
    - LSTM(input_dim, hidden_size, num_layers, dropout, batch_first=True)
    - [optional] LayerNorm(hidden_size) per-timestep
    - [optional] Residual: + Linear(input_dim -> hidden_size)(x)
    - Pooling: last / attention / mean
    - Dropout(dropout)
    - Linear(hidden_size, output_dim)

    Input: (batch, seq_len, input_dim)
    Output: (batch, output_dim)

    Args:
        cfg: LSTM configuration

    Returns:
        BiasLSTM module
    """
    return BiasLSTM(cfg)
