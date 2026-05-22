from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class EpochMetrics:
    """Structured per-epoch metrics for training diagnostics."""

    epoch: int
    lr: float
    train_loss_total: float
    train_loss_data: float
    val_loss_total: float
    val_loss_data: float

    train_loss_quat: float = 0.0
    train_loss_smooth: float = 0.0
    train_loss_temp: float = 0.0
    val_loss_quat: float = 0.0
    val_loss_smooth: float = 0.0
    val_loss_temp: float = 0.0

    grad_norm_total: float = 0.0
    grad_norm_max_param: str = ""
    grad_norm_max_value: float = 0.0

    mean_attitude_error_deg: float = 0.0
    bias_drift_rate_deg_s: float = 0.0
    temp_sensitivity_std: float = 0.0

    patience_counter: int = 0
    is_best: bool = False
    physics_warmup_active: bool = False


class PINNTrainingLogger:
    """Structured logger with JSON history and optional TensorBoard export."""

    def __init__(self, outdir: Path, enable_tensorboard: bool = False):
        self.outdir = Path(outdir)
        self.history: list[EpochMetrics] = []
        self.outdir.mkdir(parents=True, exist_ok=True)

        logger_name = f"mems_ai_calibration.training.{self.outdir.resolve()}"
        self._logger = logging.getLogger(logger_name)
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False

        log_path = self.outdir / "training.log"
        if not any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path
            for h in self._logger.handlers
        ):
            handler = logging.FileHandler(log_path)
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self._logger.addHandler(handler)

        self.writer = None
        if enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=str(self.outdir / "tb"))
            except ImportError:
                self._logger.warning("TensorBoard not available")

    def log_epoch(self, metrics: EpochMetrics) -> None:
        self.history.append(metrics)
        self._logger.info(
            "E%03d | lr=%.2e | loss=%.6f (data=%.6f quat=%.6f smooth=%.6f temp=%.6f) "
            "| val=%.6f (data=%.6f) | grad=%.4f | %s",
            metrics.epoch,
            metrics.lr,
            metrics.train_loss_total,
            metrics.train_loss_data,
            metrics.train_loss_quat,
            metrics.train_loss_smooth,
            metrics.train_loss_temp,
            metrics.val_loss_total,
            metrics.val_loss_data,
            metrics.grad_norm_total,
            "*BEST*" if metrics.is_best else "",
        )

        if metrics.grad_norm_total > 10.0:
            self._logger.warning(
                "E%d: gradient norm high (%.2f), max param=%s (%.2f)",
                metrics.epoch,
                metrics.grad_norm_total,
                metrics.grad_norm_max_param,
                metrics.grad_norm_max_value,
            )
        if metrics.train_loss_quat > 0 and metrics.train_loss_quat > 10.0 * max(
            metrics.train_loss_data, 1e-12
        ):
            self._logger.warning(
                "E%d: L_quat (%.6f) dominates L_data (%.6f)",
                metrics.epoch,
                metrics.train_loss_quat,
                metrics.train_loss_data,
            )

        if self.writer is not None:
            e = metrics.epoch
            self.writer.add_scalar("loss/total", metrics.train_loss_total, e)
            self.writer.add_scalar("loss/data", metrics.train_loss_data, e)
            self.writer.add_scalar("loss/quat", metrics.train_loss_quat, e)
            self.writer.add_scalar("loss/smooth", metrics.train_loss_smooth, e)
            self.writer.add_scalar("loss/temp", metrics.train_loss_temp, e)
            self.writer.add_scalar("val/total", metrics.val_loss_total, e)
            self.writer.add_scalar("val/data", metrics.val_loss_data, e)
            self.writer.add_scalar("grad/norm", metrics.grad_norm_total, e)
            self.writer.add_scalar("lr", metrics.lr, e)

    def log_batch(self, epoch: int, batch_idx: int, losses: dict[str, float]) -> None:
        if not losses:
            return
        self._logger.debug(
            "E%03d B%04d | %s",
            epoch,
            batch_idx,
            " ".join(f"{k}={v:.6f}" for k, v in losses.items()),
        )

    def save(self) -> None:
        records = [vars(m) for m in self.history]
        (self.outdir / "pinn_history.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self.writer is not None:
            self.writer.close()

    @staticmethod
    def compute_grad_stats(model: torch.nn.Module) -> tuple[float, str, float]:
        total_norm_sq = 0.0
        max_norm = 0.0
        max_name = ""
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            param_norm = float(p.grad.data.norm(2).item())
            total_norm_sq += param_norm * param_norm
            if param_norm > max_norm:
                max_norm = param_norm
                max_name = name
        return total_norm_sq**0.5, max_name, max_norm
