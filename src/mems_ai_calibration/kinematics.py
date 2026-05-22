from __future__ import annotations

import numpy as np


def quat_normalize(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize quaternion(s) in (w, x, y, z) format."""
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    n = np.maximum(n, eps)
    return q / n


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q = q1 ⊗ q2 for quaternions (w, x, y, z).

    Supports broadcasting for leading dimensions.
    """
    w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([w, x, y, z], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([w, -x, -y, -z], axis=-1)


def quat_from_omega(omega: np.ndarray, dt: float) -> np.ndarray:
    """Create delta quaternion from body angular rate (rad/s) over dt.

    Uses exponential map: angle = |omega| dt.
    omega: (..., 3)
    Returns: (..., 4)
    """
    theta = np.linalg.norm(omega, axis=-1, keepdims=True) * dt
    half = 0.5 * theta
    # Avoid divide-by-zero for small angles
    small = theta < 1e-8
    axis = np.zeros_like(omega)
    axis[~small[..., 0]] = omega[~small[..., 0]] / np.linalg.norm(
        omega[~small[..., 0]], axis=-1, keepdims=True
    )
    # For small angles, sin(half)/|omega| ≈ dt/2
    sin_half = np.sin(half)
    vec = axis * sin_half
    w = np.cos(half)
    dq = np.concatenate([w, vec], axis=-1)
    # Small-angle fallback
    if np.any(small):
        vec_small = 0.5 * omega[small[..., 0]] * dt
        w_small = np.ones((vec_small.shape[0], 1), dtype=omega.dtype)
        dq_small = np.concatenate([w_small, vec_small], axis=-1)
        dq[small[..., 0]] = dq_small
    return quat_normalize(dq)


def integrate_quat(omega: np.ndarray, dt: float, q0: np.ndarray | None = None) -> np.ndarray:
    """Integrate quaternion from angular rate sequence.

    omega: (N, 3)
    Returns q: (N, 4)
    """
    n = omega.shape[0]
    q = np.zeros((n, 4), dtype=np.float64)
    if q0 is None:
        q[0] = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        q[0] = quat_normalize(np.asarray(q0, dtype=np.float64))
    for k in range(1, n):
        dq = quat_from_omega(omega[k - 1], dt)
        q[k] = quat_mul(q[k - 1], dq)
        q[k] = quat_normalize(q[k])
    return q


def quat_angle_error(q_est: np.ndarray, q_true: np.ndarray) -> np.ndarray:
    """Return angular error (rad) between estimated and true quaternions.

    Uses: q_err = q_est ⊗ conj(q_true), angle = 2 arccos(|w|)
    """
    q_err = quat_mul(q_est, quat_conj(q_true))
    w = np.clip(np.abs(q_err[..., 0]), 0.0, 1.0)
    return 2.0 * np.arccos(w)
