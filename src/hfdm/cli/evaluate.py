from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from hfdm.common.config import add_config_arg, load_config, resolve_device
from hfdm.data.sequence_dataset import FdmSequenceDataset
from hfdm.evaluation.metrics import pose_metrics, risk_metrics
from hfdm.models.high_level_fdm import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate high-level FDM dynamics and risk prediction.")
    add_config_arg(parser)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_cfg = ckpt.get("model_cfg", cfg["model"])
    device = resolve_device(cfg["train"].get("device", "auto"))
    model = build_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = FdmSequenceDataset(
        Path(cfg["data"]["dataset_dir"]) / "manifest.json",
        args.split,
        history_len=cfg["data"]["history_len"],
        horizon=cfg["data"]["horizon"],
        stride=cfg["data"].get("stride", 1),
    )
    loader = DataLoader(ds, batch_size=cfg["train"].get("batch_size", 256), shuffle=False)
    pred_pose = []
    target_pose = []
    masks = []
    risk_probs = []
    target_risks = []
    with torch.no_grad():
        for batch in loader:
            b = {k: v.to(device) for k, v in batch.items()}
            out = model(b["history"], b["local_map"], b["actions"])
            pred_pose.append(out.pose.cpu())
            target_pose.append(b["target_pose"].cpu())
            masks.append(b["valid_mask"].cpu())
            risk_probs.append(out.risk_prob.cpu())
            target_risks.append(b["target_risk"].cpu())
    metrics = {}
    metrics.update(pose_metrics(torch.cat(pred_pose), torch.cat(target_pose), torch.cat(masks)))
    metrics.update(risk_metrics(torch.cat(risk_probs), torch.cat(target_risks), threshold=cfg["planner"].get("risk_threshold", 0.45)))
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")


if __name__ == "__main__":
    main()
