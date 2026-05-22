"""PiDR-style strapdown INS physics loss for IMU bias estimation.

WARNING: Code review (2026-03-19) found a fundamental mathematical issue.
The rotation residual compares R_dot_numerical vs R_dot_analytical, but both
use the SAME omega_corr, making the residual O(dt^2) and independent of bias
to first order. This is the same trivially-satisfiable flaw as PINN SO(3).

Empirical confirmation: PiDR slightly degrades EuRoC (96.00% -> 94.67%) and
gravity loss is consistently harmful across all tested weights. This matches
the theoretical analysis — the physics loss adds noise to the gradient signal.

The TRUE Klein (2026) PiDR formulation compares integrated state against
EXTERNAL measurements (GT poses) at collocation points, which we do not have
for bias-only estimation. Without an independent reference, self-consistency
checks provide no useful gradient signal.

Kept for completeness and as documentation of the negative result.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _so3_exp_map(omega: Tensor, dt: float) -> Tensor:
    """Rodrigues rotation: exp(omega * dt) -> (B, 3, 3) rotation matrices."""
    theta_vec = omega * dt  # (B, 3)
    angle = torch.linalg.norm(theta_vec, dim=-1, keepdim=True)  # (B, 1)
    safe_angle = torch.where(angle < 1e-8, torch.ones_like(angle), angle)
    axis = theta_vec / safe_angle  # (B, 3)

    K = _skew_symmetric(axis)  # (B, 3, 3)
    sin_a = torch.sin(angle).unsqueeze(-1)
    cos_a = torch.cos(angle).unsqueeze(-1)

    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0)
    R = eye + sin_a * K + (1.0 - cos_a) * (K @ K)

    # Small angle approximation
    small = (angle < 1e-8).unsqueeze(-1)
    R_small = eye + _skew_symmetric(theta_vec)
    R = torch.where(small, R_small, R)
    return R


def _skew_symmetric(v: Tensor) -> Tensor:
    """Build skew-symmetric matrix from (B, 3) vector -> (B, 3, 3)."""
    B = v.shape[0]
    zero = v.new_zeros(B)
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    return torch.stack([
        zero, -vz, vy,
        vz, zero, -vx,
        -vy, vx, zero,
    ], dim=-1).reshape(B, 3, 3)


def _rotation_error_frobenius(R_pred: Tensor, R_target: Tensor) -> Tensor:
    """Frobenius norm of rotation difference: ||R_pred - R_target||_F^2."""
    diff = R_pred - R_target
    return (diff * diff).sum(dim=(-2, -1))  # (B,)


def compute_pidr_loss(
    bias_gyro_pred: Tensor,      # (B, 3) predicted gyro bias
    omega_meas_seq: Tensor,      # (B, T, 3) measured angular velocity
    acc_meas_seq: Tensor,        # (B, T, 3) measured specific force (includes gravity)
    dt: float,
    gravity: Tensor | None = None,  # (3,) gravity vector in world frame
    rotation_weight: float = 1.0,
    velocity_weight: float = 0.1,
    window_len: int = 10,
) -> tuple[Tensor, dict]:
    """Compute PiDR strapdown INS physics residual loss.

    The loss measures how well the predicted bias makes the IMU measurements
    consistent with the strapdown INS equations of motion.

    Args:
        bias_gyro_pred: (B, 3) predicted gyroscope bias in rad/s
        omega_meas_seq: (B, T, 3) measured angular velocity
        acc_meas_seq: (B, T, 3) measured specific force (includes gravity)
        dt: timestep in seconds
        gravity: (3,) gravity vector in world frame, default [0, 0, -9.81]
        rotation_weight: weight for rotation residual
        velocity_weight: weight for velocity residual
        window_len: number of steps per integration window

    Returns:
        (loss, info_dict) where info_dict contains diagnostic values
    """
    B, T, _ = omega_meas_seq.shape
    device = omega_meas_seq.device

    if gravity is None:
        gravity = omega_meas_seq.new_tensor([0.0, 0.0, -9.81])

    # Correct angular rate with predicted bias
    bias_seq = bias_gyro_pred.unsqueeze(1).expand(B, T, 3)
    omega_corr = omega_meas_seq - bias_seq  # (B, T, 3)

    # Process in windows to avoid numerical instability
    n_windows = max(1, T // window_len)
    rotation_errors = []
    velocity_errors = []
    n_collocation = 0

    for w in range(n_windows):
        t_start = w * window_len
        t_end = min(t_start + window_len, T)
        if t_end - t_start < 2:
            continue

        # Initialize rotation at identity for each window
        R = torch.eye(3, device=device, dtype=omega_meas_seq.dtype)
        R = R.unsqueeze(0).expand(B, 3, 3).clone()

        # Initialize velocity at zero (relative within window)
        v = omega_meas_seq.new_zeros(B, 3)

        for t in range(t_start, t_end - 1):
            # Current rotation prediction
            dR = _so3_exp_map(omega_corr[:, t, :], dt)
            R_next_pred = R @ dR  # (B, 3, 3)

            # Rotation residual: ODE consistency check.
            # NOTE: This is trivially satisfiable — see module docstring.
            # R_dot_numerical ≈ R_dot_analytical by construction since both
            # use the same omega_corr[t]. The residual is O(dt^2), providing
            # negligible gradient signal w.r.t. bias_pred.
            R_dot_numerical = (R_next_pred - R) / dt  # (B, 3, 3)
            R_dot_analytical = R @ _skew_symmetric(omega_corr[:, t, :])  # (B, 3, 3)
            rot_residual = R_dot_numerical - R_dot_analytical
            rot_err = (rot_residual * rot_residual).sum(dim=(-2, -1))  # (B,)
            rotation_errors.append(rot_err)

            # Velocity dynamics: v_dot = R @ acc_corr + g
            # (We only have acc_meas which includes gravity in body frame)
            # In body frame: acc_meas = R^T @ (a_inertial - g) + b_acc
            # For gyro-only bias estimation, use acc as consistency check:
            acc_world = torch.einsum("bij,bj->bi", R, acc_meas_seq[:, t, :])  # (B, 3)
            v_dot = acc_world + gravity.unsqueeze(0)  # (B, 3)
            v_next = v + v_dot * dt

            # Velocity residual: check acceleration consistency
            if t > t_start:
                acc_world_prev = torch.einsum(
                    "bij,bj->bi", R, acc_meas_seq[:, t - 1, :]
                )
                v_dot_prev = acc_world_prev + gravity.unsqueeze(0)
                # Smoothness of acceleration in world frame
                vel_residual = v_dot - v_dot_prev
                vel_err = (vel_residual * vel_residual).sum(dim=-1)  # (B,)
                velocity_errors.append(vel_err)

            # Detach R between steps to prevent computation graph explosion.
            # Gradients still flow through each step's rot_err/vel_err since
            # those capture the single-step computation.
            R = R_next_pred.detach()
            v = v_next
            n_collocation += 1

    if not rotation_errors:
        zero = bias_gyro_pred.new_tensor(0.0, requires_grad=True)
        zero = zero + 0.0 * bias_gyro_pred.sum()
        return zero, {"n_collocation": 0, "rot_loss": 0.0, "vel_loss": 0.0}

    rot_loss = torch.stack(rotation_errors).mean()
    vel_loss = torch.stack(velocity_errors).mean() if velocity_errors else rot_loss.new_tensor(0.0)

    loss = rotation_weight * rot_loss + velocity_weight * vel_loss

    info = {
        "n_collocation": n_collocation,
        "rot_loss": float(rot_loss.item()),
        "vel_loss": float(vel_loss.item()),
        "total_loss": float(loss.item()),
    }
    return loss, info
