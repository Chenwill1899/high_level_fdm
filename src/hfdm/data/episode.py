from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Episode:
    states: np.ndarray
    twists: np.ndarray
    commands: np.ndarray
    maps: np.ndarray
    risks: np.ndarray
    dt: float
    metadata: dict[str, Any]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            states=self.states.astype(np.float32),
            twists=self.twists.astype(np.float32),
            commands=self.commands.astype(np.float32),
            maps=self.maps.astype(np.float32),
            risks=self.risks.astype(np.float32),
            dt=np.array([self.dt], dtype=np.float32),
            metadata=json.dumps(self.metadata),
        )

    @staticmethod
    def load(path: str | Path) -> "Episode":
        arr = np.load(path, allow_pickle=False)
        metadata = json.loads(str(arr["metadata"]))
        return Episode(
            states=arr["states"],
            twists=arr["twists"],
            commands=arr["commands"],
            maps=arr["maps"],
            risks=arr["risks"],
            dt=float(arr["dt"][0]),
            metadata=metadata,
        )
