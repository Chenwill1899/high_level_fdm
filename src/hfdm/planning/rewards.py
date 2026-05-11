from __future__ import annotations

import torch


def terminal_goal_cost(pred_pose: torch.Tensor, goal_xytheta: torch.Tensor, goal_weight: float, heading_weight: float = 0.0) -> torch.Tensor:
    goal_xytheta = goal_xytheta.to(pred_pose.device)
    xy = pred_pose[:, -1, :2]
    d = torch.linalg.norm(xy - goal_xytheta[:2].view(1, 2), dim=-1)
    cost = goal_weight * d
    if heading_weight > 0:
        yaw = torch.atan2(pred_pose[:, -1, 2], pred_pose[:, -1, 3])
        dyaw = torch.atan2(torch.sin(yaw - goal_xytheta[2]), torch.cos(yaw - goal_xytheta[2]))
        cost = cost + heading_weight * torch.abs(dyaw)
    return cost


def learned_risk_cost(risk_prob: torch.Tensor, risk_weight: float, threshold: float = 0.45) -> torch.Tensor:
    any_risk = risk_prob[..., -1]
    # Penalize both cumulative risk mass and threshold crossing.
    return risk_weight * (any_risk.mean(dim=-1) + (any_risk.max(dim=-1).values > threshold).float())


def action_rate_cost(actions: torch.Tensor, weight: float) -> torch.Tensor:
    if weight <= 0 or actions.shape[1] < 2:
        return torch.zeros(actions.shape[0], device=actions.device)
    return weight * torch.mean((actions[:, 1:] - actions[:, :-1]) ** 2, dim=(1, 2))
