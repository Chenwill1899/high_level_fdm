from __future__ import annotations

from pathlib import Path

import numpy as np

from hfdm.data.sequence_dataset import FdmSequenceDataset


def compute_history_stats(dataset: FdmSequenceDataset, max_samples: int = 20000) -> dict[str, np.ndarray]:
    n = min(max_samples, len(dataset))
    idxs = np.linspace(0, len(dataset) - 1, n).astype(int)
    xs = []
    for i in idxs:
        xs.append(dataset[int(i)]["history"].numpy())
    x = np.concatenate(xs, axis=0)
    return {"mean": x.mean(axis=0).astype(np.float32), "std": (x.std(axis=0) + 1e-6).astype(np.float32)}


def save_stats(stats: dict[str, np.ndarray], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **stats)


def load_stats(path: str | Path) -> dict[str, np.ndarray]:
    arr = np.load(path)
    return {"mean": arr["mean"], "std": arr["std"]}
