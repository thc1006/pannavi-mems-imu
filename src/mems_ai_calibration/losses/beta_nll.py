"""Beta-NLL loss for heteroscedastic regression.

Implements the beta-NLL loss from Seitzer et al. (2022):
"On the Pitfalls of Heteroscedastic Uncertainty Estimation with
Probabilistic Neural Networks" (ICLR 2022).

The model outputs (mean, log_var) and learns input-dependent aleatoric
uncertainty.  The beta parameter controls the variance gradient:
  beta=0  → standard NLL (unstable early training)
  beta=0.5 → recommended default (balanced)
  beta=1  → variance gradient fully detached (most stable)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BetaNLLLoss(nn.Module):
    """Beta-NLL loss for heteroscedastic regression.

    Args:
        beta: Detachment coefficient for variance gradient (0–1).
              0.5 is recommended by Seitzer et al.
    """

    def __init__(self, beta: float = 0.5):
        super().__init__()
        self.beta = beta

    def forward(
        self,
        mean: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute beta-NLL loss.

        Args:
            mean: predicted mean (batch, 3)
            log_var: predicted log-variance (batch, 3)
            target: ground truth (batch, 3)

        Returns:
            Scalar loss.
        """
        precision = torch.exp(-log_var)  # 1/sigma^2
        mse = (target - mean) ** 2

        # Beta-weighted variance gradient
        if self.beta > 0:
            detach_weight = precision.detach() ** self.beta
            loss = 0.5 * detach_weight * (log_var + mse * precision)
        else:
            loss = 0.5 * (log_var + mse * precision)

        return loss.mean()
