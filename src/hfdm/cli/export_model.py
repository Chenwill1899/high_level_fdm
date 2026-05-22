from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hfdm.common.config import add_config_arg, ensure_dir, load_config
from hfdm.data.schema import RISK_NAMES
from hfdm.models.high_level_fdm import build_model


def export_to_torchscript(
    *,
    config: dict,
    checkpoint_path: str | Path,
    out_path: str | Path | None = None,
) -> Path:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = config
    model_cfg = ckpt.get("model_cfg", cfg["model"])
    model = build_model(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    h = int(cfg["data"]["history_len"])
    n = int(cfg["data"]["horizon"])
    dummy_history = torch.zeros(1, h, model_cfg["state_dim"])
    dummy_map = torch.zeros(1, model_cfg["map_channels"], model_cfg["map_size"], model_cfg["map_size"])
    dummy_actions = torch.zeros(1, n, model_cfg["action_dim"])

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, history, local_map, actions):
            out = self.m(history, local_map, actions)
            return out.pose, torch.sigmoid(out.risk_logits), out.applied_twist

    traced = torch.jit.trace(Wrapper(model), (dummy_history, dummy_map, dummy_actions))
    out = Path(out_path) if out_path else Path(cfg["run_dir"]) / "export" / "fdm_ts.pt"
    ensure_dir(out.parent)
    traced.save(str(out))
    _write_metadata(cfg, model_cfg, out.parent / "fdm_metadata.json")
    return out


def _write_metadata(cfg: dict, model_cfg: dict, path: str | Path) -> None:
    data_cfg = cfg.get("data", {})
    geomapping_cfg = cfg.get("geomapping", {})
    metadata = {
        "horizon": int(data_cfg["horizon"]),
        "history_len": int(data_cfg["history_len"]),
        "map_size": int(model_cfg["map_size"]),
        "map_channels": int(model_cfg["map_channels"]),
        "map_resolution": float(model_cfg.get("map_resolution", 0.1)),
        "dt": float(data_cfg.get("dt", model_cfg.get("dt", 0.1))),
        "state_dim": int(model_cfg.get("state_dim", 10)),
        "action_dim": int(model_cfg.get("action_dim", 3)),
        "pose_dim": int(model_cfg.get("pose_dim", 4)),
        "risk_dim": int(model_cfg.get("risk_dim", 6)),
        "risk_names": list(data_cfg.get("risk_names") or RISK_NAMES),
        "map_max_cost": float(geomapping_cfg.get("map_max_cost", 100.0)),
    }
    Path(path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FDM model to TorchScript trace.")
    add_config_arg(parser)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = export_to_torchscript(
        config=cfg,
        checkpoint_path=args.checkpoint,
        out_path=args.out,
    )
    print(f"saved TorchScript model to {out}")


if __name__ == "__main__":
    main()
