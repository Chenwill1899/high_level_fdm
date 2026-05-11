from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class FdmBatch:
    history: torch.Tensor      # [B, H, state_dim]
    local_map: torch.Tensor    # [B, C, Hm, Wm]
    actions: torch.Tensor      # [B, N, 3]
    target_pose: torch.Tensor  # [B, N, pose_dim]
    target_risk: torch.Tensor  # [B, N, risk_dim]
    valid_mask: torch.Tensor   # [B, N]


@dataclass
class FdmOutput:
    pose: torch.Tensor         # [B, N, 4]
    risk_logits: torch.Tensor  # [B, N, K]
    applied_twist: torch.Tensor  # [B, N, 3]

    @property
    def risk_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.risk_logits)
