from __future__ import annotations

import torch

from hfdm.common.se2 import integrate_twist_torch, pose_xytheta_to_sincos_torch
from hfdm.common.typing import FdmOutput


class ConstantVelocityRollout:
    def __init__(self, dt: float, risk_dim: int = 6):
        self.dt = dt
        self.risk_dim = risk_dim

    @torch.no_grad()
    def rollout(self, history: torch.Tensor, local_map: torch.Tensor, actions: torch.Tensor) -> FdmOutput:
        pose = pose_xytheta_to_sincos_torch(integrate_twist_torch(actions, self.dt))
        risk_logits = torch.full((actions.shape[0], actions.shape[1], self.risk_dim), -8.0, device=actions.device)
        return FdmOutput(pose=pose, risk_logits=risk_logits, applied_twist=actions)


class LearnedFdmRollout:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.model.eval()

    @torch.no_grad()
    def rollout(self, history: torch.Tensor, local_map: torch.Tensor, actions: torch.Tensor) -> FdmOutput:
        return self.model.rollout_single_context(history, local_map, actions)
