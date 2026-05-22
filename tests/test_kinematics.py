"""TDD tests for kinematics.py — quaternion operations and integration."""

import numpy as np

from mems_ai_calibration.kinematics import (
    integrate_quat,
    quat_angle_error,
    quat_conj,
    quat_from_omega,
    quat_mul,
    quat_normalize,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class TestQuatNormalize:
    def test_unit_quat_unchanged(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        result = quat_normalize(q)
        np.testing.assert_allclose(result, q, atol=1e-12)

    def test_scaled_quat_becomes_unit(self):
        q = np.array([2.0, 0.0, 0.0, 0.0])
        result = quat_normalize(q)
        assert abs(np.linalg.norm(result) - 1.0) < 1e-12

    def test_arbitrary_quat(self):
        q = np.array([1.0, 1.0, 1.0, 1.0])
        result = quat_normalize(q)
        np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-12)

    def test_batch(self):
        q = np.array([[2.0, 0, 0, 0], [0, 0, 0, 3.0]])
        result = quat_normalize(q)
        norms = np.linalg.norm(result, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)


class TestQuatMul:
    def test_identity_left(self):
        q = quat_normalize(np.array([1.0, 2.0, 3.0, 4.0]))
        result = quat_mul(IDENTITY, q)
        np.testing.assert_allclose(result, q, atol=1e-12)

    def test_identity_right(self):
        q = quat_normalize(np.array([1.0, 2.0, 3.0, 4.0]))
        result = quat_mul(q, IDENTITY)
        np.testing.assert_allclose(result, q, atol=1e-12)

    def test_inverse_gives_identity(self):
        q = quat_normalize(np.array([1.0, 2.0, 3.0, 4.0]))
        result = quat_mul(q, quat_conj(q))
        # w should be ~1, xyz should be ~0
        np.testing.assert_allclose(abs(result[0]), 1.0, atol=1e-10)
        np.testing.assert_allclose(result[1:], 0.0, atol=1e-10)

    def test_non_commutative(self):
        q1 = quat_normalize(np.array([1.0, 1.0, 0.0, 0.0]))
        q2 = quat_normalize(np.array([1.0, 0.0, 1.0, 0.0]))
        r1 = quat_mul(q1, q2)
        r2 = quat_mul(q2, q1)
        # Hamilton product is NOT commutative in general
        assert not np.allclose(r1, r2)


class TestQuatConj:
    def test_conjugate_negates_vector(self):
        q = np.array([0.5, 0.5, 0.5, 0.5])
        c = quat_conj(q)
        np.testing.assert_allclose(c[0], q[0])
        np.testing.assert_allclose(c[1:], -q[1:])


class TestQuatFromOmega:
    def test_zero_omega_gives_identity(self):
        omega = np.array([0.0, 0.0, 0.0])
        dq = quat_from_omega(omega, dt=0.01)
        np.testing.assert_allclose(dq, IDENTITY, atol=1e-8)

    def test_small_angle_branch(self):
        omega = np.array([1e-12, 0.0, 0.0])
        dq = quat_from_omega(omega, dt=0.01)
        assert np.isfinite(dq).all()
        np.testing.assert_allclose(np.linalg.norm(dq), 1.0, atol=1e-10)

    def test_90deg_rotation(self):
        # 90 deg/s around z for 1 second → 90 deg rotation
        omega = np.array([0.0, 0.0, np.pi / 2])
        dq = quat_from_omega(omega, dt=1.0)
        expected_angle = np.pi / 2  # 90 degrees
        actual_angle = 2.0 * np.arccos(np.clip(abs(dq[0]), 0, 1))
        np.testing.assert_allclose(actual_angle, expected_angle, atol=1e-6)


class TestIntegrateQuat:
    def test_stationary_stays_identity(self):
        n = 100
        omega = np.zeros((n, 3))
        q = integrate_quat(omega, dt=0.01)
        for i in range(n):
            np.testing.assert_allclose(q[i], IDENTITY, atol=1e-10)

    def test_constant_rotation_accumulates(self):
        n = 100
        dt = 0.01
        omega = np.zeros((n, 3))
        omega[:, 2] = 1.0  # 1 rad/s around z
        q = integrate_quat(omega, dt=dt)
        # After 1 second (100 steps), angle should be ~1 radian
        angle = 2.0 * np.arccos(np.clip(abs(q[-1, 0]), 0, 1))
        expected = (n - 1) * dt * 1.0  # 0.99 rad
        np.testing.assert_allclose(angle, expected, atol=0.02)

    def test_output_shape(self):
        n = 50
        omega = np.zeros((n, 3))
        q = integrate_quat(omega, dt=0.01)
        assert q.shape == (n, 4)

    def test_all_unit_quaternions(self):
        n = 200
        rng = np.random.default_rng(42)
        omega = rng.standard_normal((n, 3)) * 0.5
        q = integrate_quat(omega, dt=0.01)
        norms = np.linalg.norm(q, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)


class TestQuatAngleError:
    def test_same_quat_zero_error(self):
        q = quat_normalize(np.array([[1.0, 0.1, 0.2, 0.3]] * 10))
        error = quat_angle_error(q, q)
        np.testing.assert_allclose(error, 0.0, atol=1e-10)

    def test_opposite_quat_pi_error(self):
        q1 = np.array([[1.0, 0.0, 0.0, 0.0]])
        # 180 deg rotation around z: q = [0, 0, 0, 1]
        q2 = np.array([[0.0, 0.0, 0.0, 1.0]])
        error = quat_angle_error(q1, q2)
        np.testing.assert_allclose(error, np.pi, atol=1e-6)

    def test_known_angle(self):
        # 90 deg rotation around z
        angle = np.pi / 2
        q1 = np.array([[1.0, 0.0, 0.0, 0.0]])
        q2 = np.array([[np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]])
        error = quat_angle_error(q1, q2)
        np.testing.assert_allclose(error, angle, atol=1e-6)
