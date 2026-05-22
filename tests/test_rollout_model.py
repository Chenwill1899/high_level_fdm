import pytest
import torch

from hfdm.planning.rollout_model import (
    GEOMAPPING_MUJOCO_RVIZ_GOAL_PARAMS,
    ConstantVelocityRollout,
)


def test_geomapping_mppi_params_match_current_profile():
    params = GEOMAPPING_MUJOCO_RVIZ_GOAL_PARAMS

    assert params.action_min == (0.0, -0.30, -1.2)
    assert params.action_max == (1.0, 0.30, 1.2)
    assert params.max_accel == (1.0, 0.35, 1.2)
    assert params.velocity_lag_beta == pytest.approx(0.30)
    assert params.num_trajectories == 896
    assert params.noise_std == (0.42, 0.24, 0.30)
    assert params.update_smoothing_alpha == (0.30, 0.78, 0.78)


def test_constant_rollout_can_use_geomapping_mppi_limits():
    rollout = ConstantVelocityRollout.from_geomapping_mppi(dt=0.1, risk_dim=6)
    history = torch.zeros(10, 10)
    actions = torch.tensor([[[2.0, 1.0, 3.0], [-1.0, -1.0, -3.0]]])

    out = rollout.rollout(history, torch.zeros(3, 8, 8), actions)

    assert out.applied_twist.shape == actions.shape
    assert out.applied_twist[0, 0, 0].item() == pytest.approx(0.1)
    assert out.applied_twist[0, 0, 1].item() == pytest.approx(0.035)
    assert out.applied_twist[0, 0, 2].item() == pytest.approx(0.12)
    assert out.applied_twist[0, 1, 0].item() == pytest.approx(0.03)
    assert out.applied_twist[0, 1, 1].item() == pytest.approx(0.0)
    assert out.applied_twist[0, 1, 2].item() == pytest.approx(0.0)
    assert torch.all(out.applied_twist[..., 0] >= 0.0)
