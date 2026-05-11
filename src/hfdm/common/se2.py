from __future__ import annotations

import numpy as np
import torch


def wrap_angle_np(theta: np.ndarray | float) -> np.ndarray | float:
    return (theta + np.pi) % (2 * np.pi) - np.pi


def wrap_angle_torch(theta: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(theta), torch.cos(theta))


def pose_to_sincos_np(pose: np.ndarray) -> np.ndarray:
    """pose [..., 3] -> [..., 4] as x, y, sin(yaw), cos(yaw)."""
    return np.concatenate([pose[..., :2], np.sin(pose[..., 2:3]), np.cos(pose[..., 2:3])], axis=-1)


def sincos_to_yaw_torch(sin_cos_pose: torch.Tensor) -> torch.Tensor:
    return torch.atan2(sin_cos_pose[..., 2], sin_cos_pose[..., 3])


def relative_pose_np(origin: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return target pose expressed in origin frame. Poses are [x, y, yaw]."""
    dx = target[..., 0] - origin[..., 0]
    dy = target[..., 1] - origin[..., 1]
    c = np.cos(origin[..., 2])
    s = np.sin(origin[..., 2])
    x_rel = c * dx + s * dy
    y_rel = -s * dx + c * dy
    yaw_rel = wrap_angle_np(target[..., 2] - origin[..., 2])
    return np.stack([x_rel, y_rel, yaw_rel], axis=-1)


def integrate_twist_torch(twist: torch.Tensor, dt: float) -> torch.Tensor:
    """Integrate body-frame twists into relative SE(2) pose.

    Args:
        twist: [B, N, 3], body-frame [vx, vy, wz].
        dt: step time.

    Returns:
        pose_xytheta: [B, N, 3], relative poses in initial frame.
    """
    b, n, _ = twist.shape
    x = torch.zeros(b, device=twist.device, dtype=twist.dtype)
    y = torch.zeros_like(x)
    th = torch.zeros_like(x)
    poses = []
    for k in range(n):
        vx = twist[:, k, 0]
        vy = twist[:, k, 1]
        wz = twist[:, k, 2]
        c = torch.cos(th)
        s = torch.sin(th)
        x = x + (c * vx - s * vy) * dt
        y = y + (s * vx + c * vy) * dt
        th = wrap_angle_torch(th + wz * dt)
        poses.append(torch.stack([x, y, th], dim=-1))
    return torch.stack(poses, dim=1)


def pose_xytheta_to_sincos_torch(pose: torch.Tensor) -> torch.Tensor:
    return torch.cat([pose[..., :2], torch.sin(pose[..., 2:3]), torch.cos(pose[..., 2:3])], dim=-1)
