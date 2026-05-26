from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from hfdm.common.se2 import pose_to_sincos_np, relative_pose_np
from hfdm.data.episode import Episode


class FdmSequenceDataset(Dataset):
    """Replay-buffer style n-step dataset.

    Each item is `(H_t, E_t, U_seq, P_gt, R_gt, valid_mask)`.
    The future pose labels are expressed in the robot frame at time `t`.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        history_len: int,
        horizon: int,
        stride: int = 1,
        max_episodes: int | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.base_dir = self.manifest_path.parent
        self.history_len = int(history_len)
        self.horizon = int(horizon)
        self.stride = int(stride)
        episode_files = self.manifest["splits"][split]
        if max_episodes is not None:
            episode_files = episode_files[:max_episodes]
        self.episode_paths = [self.base_dir / p for p in episode_files]
        self._cache_capacity = int(os.getenv("HFDM_EPISODE_CACHE_SIZE", "8"))
        self._episode_cache: OrderedDict[int, Episode] = OrderedDict()
        self.index: list[tuple[int, int]] = []
        for ei, ep in enumerate(self.episode_paths):
            ep = self._load_episode(ei)
            t_total = len(ep.states)
            start = self.history_len - 1
            stop = t_total - self.horizon - 1
            for t in range(start, max(start, stop), self.stride):
                self.index.append((ei, t))
        if not self.index:
            raise RuntimeError("Empty dataset index. Check history_len, horizon, and episode length.")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, t = self.index[idx]
        ep = self._load_episode(ei)
        h0 = t - self.history_len + 1
        h1 = t + 1
        f0 = t + 1
        f1 = t + 1 + self.horizon

        origin = ep.states[t]
        hist_pose_rel = relative_pose_np(origin, ep.states[h0:h1])
        hist_pose = pose_to_sincos_np(hist_pose_rel)  # [H, 4]
        hist = np.concatenate([hist_pose, ep.twists[h0:h1], ep.commands[h0:h1]], axis=-1)

        future_pose_rel = relative_pose_np(origin, ep.states[f0:f1])
        target_pose = pose_to_sincos_np(future_pose_rel)
        target_risk = ep.risks[f0:f1]
        actions = ep.commands[f0:f1]
        local_map = ep.maps[t]
        valid_mask = np.ones((self.horizon,), dtype=np.float32)

        return {
            "history": torch.from_numpy(hist.astype(np.float32)),
            "local_map": torch.from_numpy(local_map.astype(np.float32)),
            "actions": torch.from_numpy(actions.astype(np.float32)),
            "target_pose": torch.from_numpy(target_pose.astype(np.float32)),
            "target_risk": torch.from_numpy(target_risk.astype(np.float32)),
            "valid_mask": torch.from_numpy(valid_mask),
        }

    def _load_episode(self, episode_idx: int) -> Episode:
        cached = self._episode_cache.get(episode_idx)
        if cached is not None:
            self._episode_cache.move_to_end(episode_idx)
            return cached

        ep = Episode.load(self.episode_paths[episode_idx])
        self._episode_cache[episode_idx] = ep
        if len(self._episode_cache) > self._cache_capacity:
            self._episode_cache.popitem(last=False)
        return ep


def write_manifest(dataset_dir: str | Path, train_files: list[Path], val_files: list[Path], metadata: dict[str, Any]) -> Path:
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "metadata": metadata,
        "splits": {
            "train": [str(p.relative_to(dataset_dir)) for p in train_files],
            "val": [str(p.relative_to(dataset_dir)) for p in val_files],
        },
    }
    manifest_path = dataset_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path
