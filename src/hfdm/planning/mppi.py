from __future__ import annotations

from dataclasses import dataclass

import torch

from hfdm.planning.rewards import action_rate_cost, learned_risk_cost, terminal_goal_cost
from hfdm.planning.samplers import TimeCorrelatedGaussianSampler


@dataclass
class MppiConfig:
    num_samples: int
    horizon: int
    dt: float
    iterations: int
    temperature: float
    action_min: list[float]
    action_max: list[float]
    noise_std: list[float]
    noise_beta: float
    goal_weight: float
    risk_weight: float
    terminal_heading_weight: float = 0.0
    action_rate_weight: float = 0.0
    risk_threshold: float = 0.45


class MppiPlanner:
    def __init__(self, cfg: MppiConfig, rollout_model, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.rollout_model = rollout_model
        self.sampler = TimeCorrelatedGaussianSampler(
            horizon=cfg.horizon,
            action_min=cfg.action_min,
            action_max=cfg.action_max,
            noise_std=cfg.noise_std,
            beta=cfg.noise_beta,
        )
        self.mean = torch.zeros(cfg.horizon, 3, device=device)

    def reset(self) -> None:
        self.mean.zero_()

    @torch.no_grad()
    def plan(self, history: torch.Tensor, local_map: torch.Tensor, goal_xytheta: torch.Tensor) -> tuple[torch.Tensor, dict]:
        history = history.to(self.device)
        local_map = local_map.to(self.device)
        goal_xytheta = goal_xytheta.to(self.device)
        best_info = {}
        for _ in range(self.cfg.iterations):
            actions = self.sampler.sample(self.mean, self.cfg.num_samples, self.device)
            out = self.rollout_model.rollout(history, local_map, actions)
            costs = terminal_goal_cost(out.pose, goal_xytheta, self.cfg.goal_weight, self.cfg.terminal_heading_weight)
            costs = costs + learned_risk_cost(out.risk_prob, self.cfg.risk_weight, self.cfg.risk_threshold)
            costs = costs + action_rate_cost(actions, self.cfg.action_rate_weight)
            weights = torch.softmax(-(costs - costs.min()) / max(self.cfg.temperature, 1e-6), dim=0)
            self.mean = torch.sum(weights.view(-1, 1, 1) * actions, dim=0)
            best_idx = int(torch.argmin(costs).detach().cpu())
            best_info = {
                "best_cost": float(costs[best_idx].detach().cpu()),
                "best_pose": out.pose[best_idx].detach().cpu(),
                "best_risk": out.risk_prob[best_idx].detach().cpu(),
            }
        cmd = self.mean[0].clone()
        # Receding horizon shift.
        self.mean[:-1] = self.mean[1:].clone()
        self.mean[-1] = self.mean[-2]
        return cmd, best_info
