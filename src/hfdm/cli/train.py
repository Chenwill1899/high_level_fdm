from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from hfdm.common.config import add_config_arg, ensure_dir, load_config, resolve_device, save_config, seed_everything
from hfdm.data.sequence_dataset import FdmSequenceDataset
from hfdm.models.high_level_fdm import build_model
from hfdm.training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train high-level FDM.")
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 0)))
    device = resolve_device(cfg["train"].get("device", "auto"))
    run_dir = ensure_dir(cfg["run_dir"])
    save_config(cfg, run_dir / "config.yaml")

    manifest = Path(cfg["data"]["dataset_dir"]) / "manifest.json"
    train_ds = FdmSequenceDataset(
        manifest,
        "train",
        history_len=cfg["data"]["history_len"],
        horizon=cfg["data"]["horizon"],
        stride=cfg["data"].get("stride", 1),
    )
    val_ds = FdmSequenceDataset(
        manifest,
        "val",
        history_len=cfg["data"]["history_len"],
        horizon=cfg["data"]["horizon"],
        stride=cfg["data"].get("stride", 1),
    )
    shuffle_train = bool(cfg["data"].get("shuffle", True))
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"].get("batch_size", 256),
        shuffle=shuffle_train,
        num_workers=cfg["train"].get("num_workers", 0),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"].get("batch_size", 256),
        shuffle=False,
        num_workers=cfg["train"].get("num_workers", 0),
        pin_memory=(device.type == "cuda"),
    )
    model = build_model(cfg["model"])
    trainer = Trainer(model, train_loader, val_loader, cfg, device, run_dir)
    trainer.train()


if __name__ == "__main__":
    main()
