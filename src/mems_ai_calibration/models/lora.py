"""Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning.

Based on Hu et al. 2021 "LoRA: Low-Rank Adaptation of Large Language Models"
(arXiv:2106.09685).

Key idea: Freeze pretrained weights W₀ and learn low-rank decomposition
W = W₀ + BA where B ∈ R^{d_out × r}, A ∈ R^{r × d_in}, r << min(d_in, d_out).

Usage
-----
>>> model = build_lstm(cfg)
>>> model.load_state_dict(torch.load("pretrained.pt"))
>>> apply_lora(model, LoRAConfig(rank=4, alpha=8, target_modules=["fc"]))
>>> # Only LoRA params are trainable now
>>> trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
>>> # Before export: merge LoRA into base weights for zero-overhead inference
>>> merge_lora(model)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class LoRAConfig:
    """Configuration for LoRA adaptation.

    Attributes:
        rank: Rank r of low-rank matrices (default 4).
        alpha: Scaling factor; effective scale = alpha / rank.
        target_modules: List of module name patterns to replace with LoRA.
            Matches against the full dotted name (e.g. "fc", "lstm").
        dropout: Dropout applied to LoRA input.
    """

    rank: int = 4
    alpha: float = 8.0
    target_modules: list[str] = field(default_factory=lambda: ["fc"])
    dropout: float = 0.0


class LoRALinear(nn.Module):
    """Linear layer with LoRA adaptation.

    Replaces a standard nn.Linear with frozen base weights + trainable
    low-rank BA decomposition.

    Forward: y = W₀x + (alpha/r) * B @ A @ x

    Args:
        base_linear: Original nn.Linear layer (will be frozen).
        rank: Low-rank dimension.
        alpha: Scaling factor.
        dropout: Dropout probability for LoRA path.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.scaling = alpha / rank

        # Freeze base weights
        self.weight = nn.Parameter(base_linear.weight.data.clone(), requires_grad=False)
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.data.clone(), requires_grad=False)
        else:
            self.bias = None

        # Low-rank trainable matrices (on same device as base weights)
        device = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=device))
        # Kaiming initialization for A, zero init for B (starts as identity)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self._merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = nn.functional.linear(x, self.weight, self.bias)
        if self._merged:
            return base_out
        lora_out = nn.functional.linear(
            nn.functional.linear(self.lora_dropout(x), self.lora_A),
            self.lora_B,
        )
        return base_out + self.scaling * lora_out

    def merge(self) -> None:
        """Merge LoRA weights into base weights for zero-overhead inference."""
        if self._merged:
            return
        with torch.no_grad():
            self.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
        self._merged = True

    def unmerge(self) -> None:
        """Reverse merge for continued training."""
        if not self._merged:
            return
        with torch.no_grad():
            self.weight.sub_(self.scaling * (self.lora_B @ self.lora_A))
        self._merged = False

    @property
    def trainable_params(self) -> int:
        return self.lora_A.numel() + self.lora_B.numel()


def apply_lora(model: nn.Module, config: LoRAConfig) -> nn.Module:
    """Apply LoRA adaptation to a model.

    Finds all nn.Linear layers matching target_modules patterns,
    replaces them with LoRALinear, and freezes all non-LoRA parameters.

    Args:
        model: Model to adapt (modified in-place).
        config: LoRA configuration.

    Returns:
        The modified model (same object, for chaining).
    """
    # First: freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Find and replace target Linear layers
    replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(target in name for target in config.target_modules):
            continue

        lora_layer = LoRALinear(
            module, rank=config.rank, alpha=config.alpha, dropout=config.dropout
        )

        # Replace in parent
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], lora_layer)
        replaced += 1

    if replaced == 0:
        import warnings
        warnings.warn(
            f"No Linear layers matched target_modules={config.target_modules}. "
            "Model is fully frozen with no trainable LoRA parameters.",
            stacklevel=2,
        )

    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Merge all LoRA weights into base weights for zero-overhead inference.

    Args:
        model: Model with LoRA layers.

    Returns:
        The modified model.
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
    return model


def unmerge_lora(model: nn.Module) -> nn.Module:
    """Unmerge LoRA weights for continued training.

    Args:
        model: Model with merged LoRA layers.

    Returns:
        The modified model.
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
    return model


def count_lora_params(model: nn.Module) -> tuple[int, int]:
    """Count trainable and total parameters.

    Returns:
        (trainable_params, total_params)
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
