from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from hfdm.common.typing import FdmOutput


@dataclass
class FdmLossConfig:
    pose_weight: float = 1.0
    risk_weight: float = 0.7
    stop_weight: float = 0.2
    risk_pos_weight: list[float] | None = None


class FdmLoss(nn.Module):
    def __init__(self, cfg: FdmLossConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.risk_pos_weight is not None:
            self.register_buffer("risk_pos_weight", torch.tensor(cfg.risk_pos_weight, dtype=torch.float32))
        else:
            self.risk_pos_weight = None

    def forward(
        self,
        output: FdmOutput,
        target_pose: torch.Tensor,
        target_risk: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        mask = valid_mask[..., None]
        pose_loss = F.smooth_l1_loss(output.pose * mask, target_pose * mask, reduction="sum") / (mask.sum() * target_pose.shape[-1] + 1e-6)

        pos_weight = self.risk_pos_weight.to(output.risk_logits.device) if self.risk_pos_weight is not None else None
        risk_loss_raw = F.binary_cross_entropy_with_logits(
            output.risk_logits,
            target_risk,
            pos_weight=pos_weight,
            reduction="none",
        )
        risk_loss = (risk_loss_raw * mask).sum() / (mask.sum() * target_risk.shape[-1] + 1e-6)

        # After any-risk is positive, predicted pose should not keep drifting far.
        any_risk = target_risk[..., -1:] * mask
        if torch.sum(any_risk) > 0:
            # Hold at first risky target pose for each sample with a soft mask.
            stop_loss = F.smooth_l1_loss(output.pose * any_risk, target_pose * any_risk, reduction="sum") / (torch.sum(any_risk) * target_pose.shape[-1] + 1e-6)
        else:
            stop_loss = output.pose.sum() * 0.0

        total = self.cfg.pose_weight * pose_loss + self.cfg.risk_weight * risk_loss + self.cfg.stop_weight * stop_loss
        logs = {
            "loss": float(total.detach().cpu()),
            "pose": float(pose_loss.detach().cpu()),
            "risk": float(risk_loss.detach().cpu()),
            "stop": float(stop_loss.detach().cpu()),
        }
        return total, logs
