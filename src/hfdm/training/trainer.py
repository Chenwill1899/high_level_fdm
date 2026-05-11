from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hfdm.common.config import ensure_dir
from hfdm.evaluation.metrics import pose_metrics, risk_metrics
from hfdm.losses.fdm_loss import FdmLoss, FdmLossConfig


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict[str, Any],
        device: torch.device,
        run_dir: str | Path,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.run_dir = Path(run_dir)
        self.ckpt_dir = ensure_dir(self.run_dir / "checkpoints")
        train_cfg = cfg["train"]
        loss_cfg = FdmLossConfig(
            pose_weight=train_cfg.get("pose_weight", 1.0),
            risk_weight=train_cfg.get("risk_weight", 0.7),
            stop_weight=train_cfg.get("stop_weight", 0.2),
            risk_pos_weight=train_cfg.get("risk_pos_weight"),
        )
        self.loss_fn = FdmLoss(loss_cfg).to(device)
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_cfg.get("lr", 8e-4),
            weight_decay=train_cfg.get("weight_decay", 1e-4),
        )
        self.best_fde = float("inf")

    def _to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def train(self) -> None:
        epochs = int(self.cfg["train"].get("epochs", 10))
        for epoch in range(1, epochs + 1):
            self.model.train()
            pbar = tqdm(self.train_loader, desc=f"epoch {epoch}/{epochs}")
            avg_loss = 0.0
            for step, batch in enumerate(pbar, start=1):
                b = self._to_device(batch)
                out = self.model(b["history"], b["local_map"], b["actions"])
                loss, logs = self.loss_fn(out, b["target_pose"], b["target_risk"], b["valid_mask"])
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_clip = self.cfg["train"].get("grad_clip_norm", None)
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(grad_clip))
                self.opt.step()
                avg_loss += logs["loss"]
                if step % int(self.cfg["train"].get("log_interval", 50)) == 0:
                    pbar.set_postfix(loss=avg_loss / step, pose=logs["pose"], risk=logs["risk"])
            val_logs = self.validate()
            print(f"[val] epoch={epoch} " + " ".join(f"{k}={v:.4f}" for k, v in val_logs.items()))
            is_best = val_logs["fde"] < self.best_fde
            if is_best:
                self.best_fde = val_logs["fde"]
            self.save_checkpoint("best.pt" if is_best else f"epoch_{epoch:03d}.pt")

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        all_pred_pose = []
        all_target_pose = []
        all_mask = []
        all_risk_prob = []
        all_target_risk = []
        for batch in self.val_loader:
            b = self._to_device(batch)
            out = self.model(b["history"], b["local_map"], b["actions"])
            all_pred_pose.append(out.pose.detach().cpu())
            all_target_pose.append(b["target_pose"].detach().cpu())
            all_mask.append(b["valid_mask"].detach().cpu())
            all_risk_prob.append(out.risk_prob.detach().cpu())
            all_target_risk.append(b["target_risk"].detach().cpu())
        pred_pose = torch.cat(all_pred_pose, dim=0)
        target_pose = torch.cat(all_target_pose, dim=0)
        mask = torch.cat(all_mask, dim=0)
        risk_prob = torch.cat(all_risk_prob, dim=0)
        target_risk = torch.cat(all_target_risk, dim=0)
        out = {}
        out.update(pose_metrics(pred_pose, target_pose, mask))
        out.update(risk_metrics(risk_prob, target_risk))
        return out

    def save_checkpoint(self, name: str) -> None:
        path = self.ckpt_dir / name
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_cfg": self.cfg["model"],
                "train_cfg": self.cfg["train"],
            },
            path,
        )
