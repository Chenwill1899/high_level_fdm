from __future__ import annotations

import torch


def pose_metrics(pred_pose: torch.Tensor, target_pose: torch.Tensor, valid_mask: torch.Tensor) -> dict[str, float]:
    xy_err = torch.linalg.norm(pred_pose[..., :2] - target_pose[..., :2], dim=-1)
    mask = valid_mask
    ade = (xy_err * mask).sum() / (mask.sum() + 1e-6)
    fde = xy_err[:, -1].mean()
    pred_yaw = torch.atan2(pred_pose[..., 2], pred_pose[..., 3])
    target_yaw = torch.atan2(target_pose[..., 2], target_pose[..., 3])
    yaw_err = torch.abs(torch.atan2(torch.sin(pred_yaw - target_yaw), torch.cos(pred_yaw - target_yaw)))
    yaw = (yaw_err * mask).sum() / (mask.sum() + 1e-6)
    return {"ade": float(ade.cpu()), "fde": float(fde.cpu()), "yaw": float(yaw.cpu())}


def risk_metrics(risk_prob: torch.Tensor, target_risk: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    pred = (risk_prob[..., -1] > threshold).float()
    target = target_risk[..., -1]
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    tn = ((1 - pred) * (1 - target)).sum()
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-6)
    return {
        "risk_precision": float(precision.cpu()),
        "risk_recall": float(recall.cpu()),
        "risk_f1": float(f1.cpu()),
        "risk_acc": float(acc.cpu()),
    }
