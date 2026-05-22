from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch

from hfdm.common.config import add_config_arg, ensure_dir, load_config, seed_everything
from hfdm.data.normalization import compute_history_stats, save_stats
from hfdm.data.sequence_dataset import FdmSequenceDataset, write_manifest


def build_dataset_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    seed_everything(int(cfg.get("seed", 0)))
    raw_dir = Path(cfg["data"]["raw_dir"])
    dataset_dir = ensure_dir(cfg["data"]["dataset_dir"])

    raw_files = sorted(raw_dir.glob("episode_*.npz"))
    if not raw_files:
        raise FileNotFoundError(f"No episode_*.npz found in {raw_dir}")
    n_train = int(cfg["data"].get("num_train_episodes", int(0.8 * len(raw_files))))
    train_raw = raw_files[:n_train]
    val_raw = raw_files[n_train:]

    train_files = []
    val_files = []
    for split, files, out_list in [("train", train_raw, train_files), ("val", val_raw, val_files)]:
        split_dir = ensure_dir(dataset_dir / split)
        for p in files:
            dst = split_dir / p.name
            if not dst.exists():
                shutil.copy(p, dst)
            out_list.append(dst)

    metadata = {
        "history_len": cfg["data"]["history_len"],
        "horizon": cfg["data"]["horizon"],
        "dt": cfg["data"]["dt"],
        "risk_names": cfg["data"].get("risk_names"),
    }
    manifest = write_manifest(dataset_dir, train_files, val_files, metadata)
    train_ds = FdmSequenceDataset(
        manifest,
        "train",
        history_len=cfg["data"]["history_len"],
        horizon=cfg["data"]["horizon"],
        stride=cfg["data"].get("stride", 1),
    )
    val_sequence_count = 0
    if val_files:
        val_ds = FdmSequenceDataset(
            manifest,
            "val",
            history_len=cfg["data"]["history_len"],
            horizon=cfg["data"]["horizon"],
            stride=cfg["data"].get("stride", 1),
        )
        val_sequence_count = len(val_ds)
    else:
        val_ds = None
    stats = compute_history_stats(train_ds)
    save_stats(stats, dataset_dir / "history_stats.npz")
    info = {
        "num_episodes_train": len(train_files),
        "num_episodes_val": len(val_files),
        "num_sequences_train": len(train_ds),
        "num_sequences_val": val_sequence_count,
        "manifest": str(manifest),
    }
    tensorboard_log_dir = write_dataset_tensorboard(cfg, train_ds, val_ds, info)
    if tensorboard_log_dir is not None:
        info["tensorboard_log_dir"] = str(tensorboard_log_dir)
    with open(dataset_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"dataset built at {dataset_dir}; train_sequences={len(train_ds)}")
    if tensorboard_log_dir is not None:
        print(f"dataset TensorBoard logs written to {tensorboard_log_dir}")
    return info


def write_dataset_tensorboard(
    cfg: dict[str, Any],
    train_ds: FdmSequenceDataset,
    val_ds: FdmSequenceDataset | None,
    info: dict[str, Any],
) -> Path | None:
    tb_cfg = cfg.get("data", {}).get("tensorboard", {})
    if not bool(tb_cfg.get("enabled", False)):
        return None
    from torch.utils.tensorboard import SummaryWriter

    log_dir = Path(tb_cfg.get("log_dir", Path(cfg["run_dir"]) / "tensorboard" / "dataset"))
    log_dir.mkdir(parents=True, exist_ok=True)
    sample_count = max(1, int(tb_cfg.get("num_samples", 8)))
    writer = SummaryWriter(log_dir=str(log_dir))
    try:
        writer.add_scalar("dataset/num_episodes_train", int(info["num_episodes_train"]), 0)
        writer.add_scalar("dataset/num_episodes_val", int(info["num_episodes_val"]), 0)
        writer.add_scalar("dataset/num_sequences_train", int(info["num_sequences_train"]), 0)
        writer.add_scalar("dataset/num_sequences_val", int(info["num_sequences_val"]), 0)
        writer.add_scalar("dataset/history_len", int(cfg["data"]["history_len"]), 0)
        writer.add_scalar("dataset/horizon", int(cfg["data"]["horizon"]), 0)
        writer.add_scalar("dataset/dt", float(cfg["data"]["dt"]), 0)
        _write_split_tensorboard(writer, "train", train_ds, sample_count, cfg["data"].get("risk_names", []))
        if val_ds is not None:
            _write_split_tensorboard(writer, "val", val_ds, sample_count, cfg["data"].get("risk_names", []))
    finally:
        writer.flush()
        writer.close()
    return log_dir


def _write_split_tensorboard(
    writer,
    split: str,
    dataset: FdmSequenceDataset,
    sample_count: int,
    risk_names: list[str],
) -> None:
    count = min(sample_count, len(dataset))
    maps = []
    risks = []
    for idx in range(count):
        sample = dataset[idx]
        maps.append(sample["local_map"])
        risks.append(sample["target_risk"])
    if not maps:
        return
    map_batch = torch.stack(maps, dim=0).to(torch.float32)
    risk_batch = torch.stack(risks, dim=0).to(torch.float32)
    writer.add_images(f"dataset/{split}/local_maps", map_batch, 0)
    writer.add_histogram(f"dataset/{split}/map_values", map_batch, 0)
    writer.add_histogram(f"dataset/{split}/risk_values", risk_batch, 0)
    for idx, name in enumerate(risk_names[: risk_batch.shape[-1]]):
        values = risk_batch[:, :, idx]
        writer.add_scalar(f"dataset/{split}/risk_rate/{name}", float(torch.mean(values)), 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FDM dataset manifest from raw episodes.")
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_dataset_from_config(cfg)


if __name__ == "__main__":
    main()
