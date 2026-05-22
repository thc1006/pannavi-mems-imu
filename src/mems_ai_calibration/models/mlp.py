from __future__ import annotations

from dataclasses import dataclass

from torch import nn


@dataclass
class MLPConfig:
    input_dim: int = 18
    hidden: list[int] | None = None
    dropout: float = 0.0
    output_dim: int = 3


def build_mlp(cfg: MLPConfig) -> nn.Module:
    hidden = cfg.hidden or [64, 64]
    layers: list[nn.Module] = []
    dim = cfg.input_dim
    for h in hidden:
        layers.append(nn.Linear(dim, h))
        layers.append(nn.ReLU())
        if cfg.dropout and cfg.dropout > 0:
            layers.append(nn.Dropout(p=float(cfg.dropout)))
        dim = h
    layers.append(nn.Linear(dim, cfg.output_dim))
    return nn.Sequential(*layers)