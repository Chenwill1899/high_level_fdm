from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hfdm.common.config import add_config_arg, ensure_dir, load_config
from hfdm.models.high_level_fdm import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FDM model to TorchScript trace.")
    add_config_arg(parser)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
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
    out = Path(args.out) if args.out else Path(cfg["run_dir"]) / "export" / "fdm_ts.pt"
    ensure_dir(out.parent)
    traced.save(str(out))
    print(f"saved TorchScript model to {out}")


if __name__ == "__main__":
    main()
