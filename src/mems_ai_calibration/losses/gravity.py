"""Gravity-alignment self-supervised loss for IMU bias estimation.

Uses accelerometer readings (which include gravity) to constrain gyroscope
bias estimates without requiring ground-truth labels.

Key difference from PINN (SO(3) quaternion integration, proven harmful in
390 experiments): this operates on short windows with quasi-static filtering,
avoiding numerical instability from long-horizon integration.

Math:
    1. omega_corr = omega_meas - b_hat  (bias-corrected angular rate)
    2. Short-window rotation: R_t = R_{t-1} * exp(omega_corr_t * dt)
    3. Gravity in body frame: g_body = R_t^T @ [0, 0, -g]
    4. Loss = mean(||g_body - acc_meas||^2)  (quasi-static segments only)
"""

from __future__ import annotations

import torch
from torch import Tensor


def _so3_exp_map(omega: Tensor, dt: float) -> Tensor:
    """Rodrigues rotation: exp(omega * dt) → (B, 3, 3) rotation matrices.

    Args:
        omega: (B, 3) angular velocity in rad/s
        dt: timestep in seconds

    Returns:
        (B, 3, 3) rotation matrices
    """
    theta_vec = omega * dt  # (B, 3)
    angle = torch.linalg.norm(theta_vec, dim=-1, keepdim=True)  # (B, 1)
    # Avoid division by zero for near-zero rotations
    safe_angle = torch.where(angle < 1e-8, torch.ones_like(angle), angle)

    axis = theta_vec / safe_angle  # (B, 3)

    # Skew-symmetric matrix K from axis
    K = _skew_symmetric(axis)  # (B, 3, 3)

    sin_a = torch.sin(angle).unsqueeze(-1)  # (B, 1, 1)
    cos_a = torch.cos(angle).unsqueeze(-1)  # (B, 1, 1)

    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0)
    R = eye + sin_a * K + (1.0 - cos_a) * (K @ K)

    # For very small angles, R ≈ I + K
    small = (angle < 1e-8).unsqueeze(-1)  # (B, 1, 1)
    R_small = eye + _skew_symmetric(theta_vec)
    R = torch.where(small, R_small, R)

    return R


def _skew_symmetric(v: Tensor) -> Tensor:
    """Build skew-symmetric matrix from (B, 3) vector → (B, 3, 3)."""
    B = v.shape[0]
    zero = v.new_zeros(B)
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    return torch.stack([
        zero, -vz, vy,
        vz, zero, -vx,
        -vy, vx, zero,
    ], dim=-1).reshape(B, 3, 3)


def compute_gravity_alignment_loss(
    bias_pred: Tensor,           # (B, 3)
    omega_meas_seq: Tensor,      # (B, T, 3)
    acc_meas_seq: Tensor,        # (B, T, 3)
    dt: float,
    gravity_mag: float = 9.81,
    static_threshold: float = 0.5,
    window_len: int = 20,
) -> tuple[Tensor, dict]:
    """Compute gravity-alignment loss for IMU bias estimation.

    Only quasi-static segments (||omega_corr|| < threshold) contribute
    to the loss. Rotation is integrated over short windows to avoid
    numerical instability.

    Args:
        bias_pred: (B, 3) predicted gyroscope bias in rad/s
        omega_meas_seq: (B, T, 3) measured angular velocity
        acc_meas_seq: (B, T, 3) measured acceleration (includes gravity)
        dt: timestep in seconds
        gravity_mag: expected gravity magnitude (m/s^2)
        static_threshold: max angular rate norm for quasi-static filter (rad/s)
        window_len: max integration window length (timesteps)

    Returns:
        (loss, info_dict) where info_dict contains diagnostic values
    """
    B, T, _ = omega_meas_seq.shape
    device = omega_meas_seq.device

    # Correct angular rate with predicted bias
    bias_seq = bias_pred.unsqueeze(1).expand(B, T, 3)
    omega_corr = omega_meas_seq - bias_seq  # (B, T, 3)

    # Quasi-static filter: per-timestep angular rate norm
    omega_norm = torch.linalg.norm(omega_corr, dim=-1)  # (B, T)
    is_static = omega_norm < static_threshold  # (B, T)

    # Reference gravity vector in world frame
    g_world = omega_meas_seq.new_tensor([0.0, 0.0, -gravity_mag])  # (3,)

    # Process windows of length window_len
    n_windows = max(1, T // window_len)
    gravity_errors = []
    n_static_total = 0

    for w in range(n_windows):
        t_start = w * window_len
        t_end = min(t_start + window_len, T)

        # Integrate rotation over window
        R = torch.eye(3, device=device, dtype=omega_meas_seq.dtype).unsqueeze(0).expand(B, 3, 3).clone()

        for t in range(t_start, t_end):
            static_mask = is_static[:, t]  # (B,)
            if not static_mask.any():
                continue

            dR = _so3_exp_map(omega_corr[:, t, :], dt)  # (B, 3, 3)
            R = R @ dR

            # Gravity in body frame: R^T @ g_world
            g_body = torch.einsum("bij,j->bi", R.transpose(1, 2), g_world)  # (B, 3)

            # Error: difference between predicted gravity and measured acceleration
            acc_t = acc_meas_seq[:, t, :]  # (B, 3)
            err = g_body - acc_t  # (B, 3)
            err_sq = (err * err).sum(dim=-1)  # (B,)

            # Only count static samples
            masked_err = err_sq * static_mask.float()
            gravity_errors.append(masked_err)
            n_static_total += int(static_mask.sum().item())

    if not gravity_errors or n_static_total == 0:
        zero = bias_pred.new_tensor(0.0, requires_grad=True)
        # Ensure gradient flows back
        zero = zero + 0.0 * bias_pred.sum()
        return zero, {"n_static": 0, "mean_gravity_error": 0.0}

    all_errors = torch.stack(gravity_errors, dim=0)  # (n_steps, B)
    # Mean over all static samples
    loss = all_errors.sum() / max(n_static_total, 1)

    info = {
        "n_static": n_static_total,
        "mean_gravity_error": float(loss.item()),
    }
    return loss, info
