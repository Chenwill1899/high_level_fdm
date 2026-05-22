from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hfdm.common.se2 import integrate_twist_torch, pose_xytheta_to_sincos_torch
from hfdm.common.typing import FdmOutput


@dataclass(frozen=True)
class GeomappingMppiParams:
    """MPPI rollout parameters mirrored from Geomapping_ros2's MuJoCo RViz profile."""

    action_min: tuple[float, float, float] = (0.0, -0.30, -1.2)
    action_max: tuple[float, float, float] = (1.0, 0.30, 1.2)
    max_accel: tuple[float, float, float] = (1.0, 0.35, 1.2)
    velocity_lag_beta: float = 0.30
    num_trajectories: int = 896
    noise_std: tuple[float, float, float] = (0.42, 0.24, 0.30)
    update_smoothing_alpha: tuple[float, float, float] = (0.30, 0.78, 0.78)
    control_weight: float = 0.015
    smooth_weight: float = 2.0
    accel_weight: float = 0.45
    lateral_weight: float = 0.35
    yaw_rate_weight: float = 0.32
    jerk_weight: float = 0.65
    allow_reverse: bool = False

    @classmethod
    def from_geomapping_config(cls, config: dict[str, Any]) -> "GeomappingMppiParams":
        """Build params from a loaded Geomapping MPPI YAML dictionary."""
        robot = config.get("robot", {})
        mppi = config.get("mppi", {})
        motion_policy = config.get("motion_policy", {})
        allow_reverse = bool(motion_policy.get("allow_reverse", False))
        min_vx = (
            -float(robot.get("max_vx", 1.0))
            if allow_reverse
            else float(robot.get("min_vx", 0.0))
        )
        return cls(
            action_min=(
                min_vx,
                -float(robot.get("max_vy", 0.30)),
                -float(robot.get("max_wz", 1.2)),
            ),
            action_max=(
                float(robot.get("max_vx", 1.0)),
                float(robot.get("max_vy", 0.30)),
                float(robot.get("max_wz", 1.2)),
            ),
            max_accel=(
                float(robot.get("max_ax", 1.0)),
                float(robot.get("max_ay", 0.35)),
                float(robot.get("max_awz", 1.2)),
            ),
            velocity_lag_beta=float(robot.get("velocity_lag_beta", 0.30)),
            num_trajectories=int(mppi.get("num_trajectories", 896)),
            noise_std=tuple(float(v) for v in mppi.get("std_normal", [0.42, 0.24, 0.30])),
            update_smoothing_alpha=tuple(
                float(v) for v in mppi.get("update_smoothing_alpha", [0.30, 0.78, 0.78])
            ),
            control_weight=float(mppi.get("control_weight", 0.015)),
            smooth_weight=float(mppi.get("smooth_weight", 2.0)),
            accel_weight=float(mppi.get("accel_weight", 0.45)),
            lateral_weight=float(mppi.get("lateral_weight", 0.35)),
            yaw_rate_weight=float(mppi.get("yaw_rate_weight", 0.32)),
            jerk_weight=float(mppi.get("jerk_weight", 0.65)),
            allow_reverse=allow_reverse,
        )

    def action_bounds(self) -> tuple[list[float], list[float]]:
        return list(self.action_min), list(self.action_max)


GEOMAPPING_MUJOCO_RVIZ_GOAL_PARAMS = GeomappingMppiParams()


def _as_action_tensor(values: tuple[float, float, float], actions: torch.Tensor) -> torch.Tensor:
    return torch.tensor(values, device=actions.device, dtype=actions.dtype).view(1, 3)


def _last_measured_twist(history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    if history.dim() == 2 and history.shape[-1] >= 7:
        twist = history[-1, 4:7].to(device=actions.device, dtype=actions.dtype).view(1, 3)
        return twist.expand(actions.shape[0], -1).clone()
    if history.dim() == 3 and history.shape[-1] >= 7:
        twist = history[:, -1, 4:7].to(device=actions.device, dtype=actions.dtype)
        if twist.shape[0] == actions.shape[0]:
            return twist.clone()
        if twist.shape[0] == 1:
            return twist.expand(actions.shape[0], -1).clone()
    return torch.zeros(actions.shape[0], 3, device=actions.device, dtype=actions.dtype)


def apply_geomapping_mppi_rollout_params(
    history: torch.Tensor,
    actions: torch.Tensor,
    dt: float,
    params: GeomappingMppiParams = GEOMAPPING_MUJOCO_RVIZ_GOAL_PARAMS,
) -> torch.Tensor:
    """Apply Geomapping-style control limits before integrating candidate rollouts."""
    action_min = _as_action_tensor(params.action_min, actions)
    action_max = _as_action_tensor(params.action_max, actions)
    max_delta = _as_action_tensor(params.max_accel, actions) * float(dt)
    commands = torch.maximum(
        torch.minimum(actions, action_max.view(1, 1, 3)),
        action_min.view(1, 1, 3),
    )

    beta = max(0.0, min(float(params.velocity_lag_beta), 1.0))
    prev_real = torch.maximum(
        torch.minimum(_last_measured_twist(history, actions), action_max),
        action_min,
    )
    applied = []
    for step in range(commands.shape[1]):
        lagged = beta * prev_real + (1.0 - beta) * commands[:, step, :]
        delta = torch.maximum(torch.minimum(lagged - prev_real, max_delta), -max_delta)
        control = torch.maximum(torch.minimum(prev_real + delta, action_max), action_min)
        applied.append(control)
        prev_real = control
    return torch.stack(applied, dim=1)


class ConstantVelocityRollout:
    def __init__(
        self,
        dt: float,
        risk_dim: int = 6,
        mppi_params: GeomappingMppiParams | None = None,
    ):
        self.dt = dt
        self.risk_dim = risk_dim
        self.mppi_params = mppi_params

    @classmethod
    def from_geomapping_mppi(cls, dt: float, risk_dim: int = 6) -> "ConstantVelocityRollout":
        return cls(
            dt=dt,
            risk_dim=risk_dim,
            mppi_params=GEOMAPPING_MUJOCO_RVIZ_GOAL_PARAMS,
        )

    @torch.no_grad()
    def rollout(
        self,
        history: torch.Tensor,
        local_map: torch.Tensor,
        actions: torch.Tensor,
    ) -> FdmOutput:
        applied_twist = actions
        if self.mppi_params is not None:
            applied_twist = apply_geomapping_mppi_rollout_params(
                history,
                actions,
                self.dt,
                self.mppi_params,
            )
        pose = pose_xytheta_to_sincos_torch(
            integrate_twist_torch(applied_twist, self.dt),
        )
        risk_logits = torch.full(
            (actions.shape[0], actions.shape[1], self.risk_dim),
            -8.0,
            device=actions.device,
        )
        return FdmOutput(pose=pose, risk_logits=risk_logits, applied_twist=applied_twist)


class LearnedFdmRollout:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.model.eval()

    @torch.no_grad()
    def rollout(
        self,
        history: torch.Tensor,
        local_map: torch.Tensor,
        actions: torch.Tensor,
    ) -> FdmOutput:
        return self.model.rollout_single_context(history, local_map, actions)
