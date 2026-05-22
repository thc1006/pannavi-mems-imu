"""Self-supervised pretraining for IMU foundation model.

Implements Masked IMU Modeling (MIM): randomly masks 15% of timesteps
and trains the model to predict the original raw IMU values.

Inspired by:
- BERT (Devlin et al. 2019): masked language modeling
- TartanIMU (CVPR 2025): multi-dataset IMU pretraining
- MAE (He et al. 2022): masked autoencoders

Usage
-----
>>> model = build_foundation(cfg)
>>> pretrain_result = masked_imu_pretrain(model, train_loader, epochs=50)
>>> torch.save(model.state_dict(), "pretrained.pt")
>>> # Then fine-tune with LoRA for specific task
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .models.foundation import IMUTransformerEncoder
from .training import configure_torch_for_device


class MaskedIMUPretrainer(nn.Module):
    """Wrapper for masked IMU modeling pretraining.

    Replaces the classification head with a reconstruction head that
    predicts masked input values.
    """

    def __init__(self, encoder: IMUTransformerEncoder, mask_ratio: float = 0.15):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        # Reconstruction head: predict original input at masked positions
        self.reconstruction_head = nn.Linear(
            encoder.cfg.d_model, encoder.cfg.input_dim
        )
        # Learnable mask token
        self.mask_token = nn.Parameter(
            torch.randn(1, 1, encoder.cfg.input_dim) * 0.02
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with masking.

        Args:
            x: (batch, seq_len, input_dim) raw IMU data.
            mask: Optional pre-computed mask (batch, seq_len). True = masked.

        Returns:
            (predictions, targets, mask):
                predictions: (batch, seq_len, input_dim) reconstructed values
                targets: (batch, seq_len, input_dim) original values
                mask: (batch, seq_len) boolean mask
        """
        B, T, D = x.shape

        if mask is None:
            mask = torch.rand(B, T, device=x.device) < self.mask_ratio

        # Replace masked positions with mask token
        x_masked = x.clone()
        x_masked[mask] = self.mask_token.squeeze(0).squeeze(0).expand(mask.sum(), -1)

        # Encode
        h = self.encoder.input_proj(x_masked)  # (B, T, d_model)

        if self.encoder.cls_token is not None:
            cls = self.encoder.cls_token.expand(B, -1, -1)
            h = torch.cat([cls, h], dim=1)

        seq_len = h.size(1)
        h = h + self.encoder.pos_embed[:, :seq_len, :]
        h = self.encoder.dropout(h)
        h = self.encoder.encoder(h)

        # Extract sequence positions (skip CLS if present)
        if self.encoder.cls_token is not None:
            h_seq = h[:, 1:, :]  # (B, T, d_model)
        else:
            h_seq = h  # (B, T, d_model)

        # Reconstruct
        predictions = self.reconstruction_head(h_seq)  # (B, T, input_dim)

        return predictions, x, mask


def masked_imu_pretrain(
    model: IMUTransformerEncoder,
    train_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    mask_ratio: float = 0.15,
    warmup_epochs: int = 5,
    gradient_clip: float = 1.0,
    device: str | torch.device = "cpu",
    outdir: str | Path | None = None,
    seed: int = 42,
    use_tf32: bool = True,
    matmul_precision: str = "high",
    cudnn_benchmark: bool = False,
) -> dict:
    """Run masked IMU modeling pretraining.

    Args:
        model: IMUTransformerEncoder to pretrain.
        train_loader: DataLoader yielding (batch, seq_len, input_dim) tensors.
            Each item can be a single tensor or (tensor, label) tuple.
        epochs: Number of pretraining epochs.
        lr: Peak learning rate.
        mask_ratio: Fraction of timesteps to mask.
        warmup_epochs: Number of warmup epochs.
        gradient_clip: Max gradient norm.
        device: Device for training.
        outdir: Optional directory to save checkpoints.
        seed: Random seed.

    Returns:
        Dict with pretraining metrics.
    """
    torch.manual_seed(seed)
    device = torch.device(device)
    configure_torch_for_device(
        device,
        use_tf32=use_tf32,
        matmul_precision=matmul_precision,
        cudnn_benchmark=cudnn_benchmark,
    )

    pretrainer = MaskedIMUPretrainer(model, mask_ratio=mask_ratio).to(device)
    optimizer = torch.optim.AdamW(pretrainer.parameters(), lr=lr, weight_decay=1e-4)

    effective_T = max(epochs - warmup_epochs, 1)
    scheduler = CosineAnnealingLR(optimizer, T_max=effective_T, eta_min=1e-6)

    loss_fn = nn.MSELoss()
    best_loss = float("inf")
    history: list[dict] = []

    for epoch in range(epochs):
        if epoch < warmup_epochs:
            warmup_lr = lr * (epoch + 1) / warmup_epochs
            for g in optimizer.param_groups:
                g["lr"] = warmup_lr

        pretrainer.train()
        epoch_losses: list[float] = []

        for batch in tqdm(train_loader, desc=f"pretrain e{epoch+1}/{epochs}"):
            # Handle both (x,) and (x, y) formats
            if isinstance(batch, (list, tuple)):
                x = batch[0]
            else:
                x = batch

            x = x.to(device)
            pred, target, mask = pretrainer(x)

            # Only compute loss on masked positions
            if mask.any():
                loss = loss_fn(pred[mask], target[mask])
            else:
                loss = loss_fn(pred, target)

            optimizer.zero_grad()
            loss.backward()
            if gradient_clip > 0:
                clip_grad_norm_(pretrainer.parameters(), gradient_clip)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        if epoch >= warmup_epochs:
            scheduler.step()

        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        history.append({"epoch": epoch + 1, "loss": mean_loss})

        if mean_loss < best_loss:
            best_loss = mean_loss
            if outdir is not None:
                out = Path(outdir)
                out.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), out / "pretrained.pt")

    return {
        "best_loss": best_loss,
        "final_loss": history[-1]["loss"] if history else float("nan"),
        "epochs_trained": len(history),
        "history": history,
    }
