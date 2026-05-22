"""Tests for PiDR strapdown INS physics loss."""

import pytest
import torch

from mems_ai_calibration.losses.pidr import compute_pidr_loss


@pytest.fixture
def device():
    return torch.device("cpu")


def _make_static_imu(B: int, T: int, dt: float = 0.005, device: str = "cpu"):
    """Create synthetic static IMU data (sensor at rest).

    At rest: omega_meas = bias, acc_meas = [0, 0, 9.81] (gravity in body frame).
    """
    true_bias = torch.tensor([0.01, -0.02, 0.005]).unsqueeze(0).expand(B, 3)
    omega_meas = true_bias.unsqueeze(1).expand(B, T, 3).clone()
    acc_meas = torch.zeros(B, T, 3)
    acc_meas[:, :, 2] = 9.81  # gravity in body frame (sensor upright)
    return omega_meas.to(device), acc_meas.to(device), true_bias.to(device), dt


class TestPiDRLossBasics:
    def test_output_shape(self, device):
        B, T = 4, 50
        omega, acc, _, dt = _make_static_imu(B, T)
        bias_pred = torch.zeros(B, 3, requires_grad=True)

        loss, info = compute_pidr_loss(bias_pred, omega, acc, dt)

        assert loss.shape == ()
        assert loss.requires_grad
        assert "n_collocation" in info
        assert info["n_collocation"] > 0

    def test_zero_bias_on_zero_omega_gives_low_loss(self, device):
        """If omega_meas = 0 (no bias, no rotation), loss should be near zero."""
        B, T = 4, 50
        dt = 0.005
        omega = torch.zeros(B, T, 3)
        acc = torch.zeros(B, T, 3)
        acc[:, :, 2] = 9.81
        bias_pred = torch.zeros(B, 3, requires_grad=True)

        loss, info = compute_pidr_loss(bias_pred, omega, acc, dt)
        # With zero angular rate and zero bias, rotation is identity throughout
        # R_dot numerical ≈ 0, R_dot analytical ≈ 0, residual ≈ 0
        assert loss.item() < 1e-6

    def test_gradient_flows_to_bias(self, device):
        """Loss must have gradient with respect to bias_pred."""
        B, T = 4, 50
        omega, acc, _, dt = _make_static_imu(B, T)
        bias_pred = torch.randn(B, 3, requires_grad=True)

        loss, _ = compute_pidr_loss(bias_pred, omega, acc, dt)
        loss.backward()

        assert bias_pred.grad is not None
        assert bias_pred.grad.shape == (B, 3)
        assert not torch.all(bias_pred.grad == 0)

    def test_correct_bias_reduces_loss(self, device):
        """Using the true bias should give lower loss than a wrong bias."""
        B, T = 4, 50
        omega, acc, true_bias, dt = _make_static_imu(B, T)

        # Loss with wrong bias
        wrong_bias = torch.zeros(B, 3, requires_grad=True)
        loss_wrong, _ = compute_pidr_loss(wrong_bias, omega, acc, dt)

        # Loss with correct bias
        correct_bias = true_bias.clone().requires_grad_(True)
        loss_correct, _ = compute_pidr_loss(correct_bias, omega, acc, dt)

        # Correcting for the true bias should give lower loss
        assert loss_correct.item() < loss_wrong.item()

    def test_window_len_parameter(self, device):
        """Different window lengths should produce valid results."""
        B, T = 4, 100
        omega, acc, _, dt = _make_static_imu(B, T)
        bias_pred = torch.zeros(B, 3, requires_grad=True)

        for wl in [5, 10, 20, 50]:
            loss, info = compute_pidr_loss(bias_pred, omega, acc, dt, window_len=wl)
            assert loss.shape == ()
            assert info["n_collocation"] > 0

    def test_short_sequence(self, device):
        """Should handle sequences shorter than window_len gracefully."""
        B, T = 4, 5
        omega, acc, _, dt = _make_static_imu(B, T)
        bias_pred = torch.zeros(B, 3, requires_grad=True)

        loss, info = compute_pidr_loss(bias_pred, omega, acc, dt, window_len=10)
        assert loss.shape == ()

    def test_custom_gravity(self, device):
        """Should accept custom gravity vector."""
        B, T = 4, 50
        omega, acc, _, dt = _make_static_imu(B, T)
        bias_pred = torch.zeros(B, 3, requires_grad=True)

        custom_g = torch.tensor([0.0, 0.0, -9.78])  # slightly different
        loss, _ = compute_pidr_loss(bias_pred, omega, acc, dt, gravity=custom_g)
        assert loss.shape == ()
        assert loss.requires_grad
