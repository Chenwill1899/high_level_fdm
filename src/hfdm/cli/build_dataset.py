from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from hfdm.common.config import add_config_arg, ensure_dir, load_config, seed_everything
from hfdm.data.normalization import compute_history_stats, save_stats
from hfdm.data.sequence_dataset import FdmSequenceDataset, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FDM dataset manifest from raw episodes.")
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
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
    stats = compute_history_stats(train_ds)
    save_stats(stats, dataset_dir / "history_stats.npz")
    with open(dataset_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump({"num_sequences_train": len(train_ds), "manifest": str(manifest)}, f, indent=2)
    print(f"dataset built at {dataset_dir}; train_sequences={len(train_ds)}")


if __name__ == "__main__":
    main()
