from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from hfdm.common.config import add_config_arg, ensure_dir, load_config, seed_everything
from hfdm.envs.cube2d import Cube2DConfig, Cube2DEnv


def _make_env(cfg: dict, seed: int) -> Cube2DEnv:
    collect = cfg["collect"]
    c = Cube2DConfig(
        dt=cfg["data"]["dt"],
        world_size=collect.get("world_size", 8.0),
        map_size=collect.get("map_size", 64),
        map_resolution=collect.get("map_resolution", 0.1),
        num_obstacles=collect.get("num_obstacles", 10),
        robot_radius=collect.get("robot_radius", 0.25),
        action_min=tuple(collect.get("action_min", [-0.8, -0.45, -1.2])),
        action_max=tuple(collect.get("action_max", [0.8, 0.45, 1.2])),
        seed=seed,
    )
    return Cube2DEnv(c)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect FDM episodes from cube/simple simulator.")
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 0)))

    raw_dir = ensure_dir(cfg["data"]["raw_dir"])
    if raw_dir.exists():
        # Keep old directory if it contains non-episode files, but clean generated episodes.
        for p in raw_dir.glob("episode_*.npz"):
            p.unlink()
    total_train = int(cfg["data"].get("num_train_episodes", 80))
    total_val = int(cfg["data"].get("num_val_episodes", 16))
    total = total_train + total_val
    steps = int(cfg["data"].get("episode_steps", 180))
    beta = float(cfg["collect"].get("command_time_correlation", 0.92))
    noise_std = np.asarray(cfg["collect"].get("command_noise_std", [0.2, 0.12, 0.35]), dtype=np.float32)

    files: list[str] = []
    for i in range(total):
        env = _make_env(cfg, seed=int(cfg.get("seed", 0)) + i)
        ep = env.collect_episode(steps=steps, command_beta=beta, command_noise_std=noise_std)
        path = raw_dir / f"episode_{i:05d}.npz"
        ep.save(path)
        files.append(path.name)
        print(f"saved {path}")

    meta = {
        "num_train_episodes": total_train,
        "num_val_episodes": total_val,
        "dt": cfg["data"]["dt"],
        "risk_names": cfg["data"].get("risk_names"),
        "files": files,
    }
    with open(raw_dir / "raw_manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # Save a copy of the config next to data for reproducibility.
    shutil.copy(args.config, raw_dir / "collect_config.yaml")


if __name__ == "__main__":
    main()
