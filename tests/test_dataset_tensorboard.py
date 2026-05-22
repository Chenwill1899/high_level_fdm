from __future__ import annotations

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from hfdm.data.episode import Episode


def _episode(length: int) -> Episode:
    states = np.zeros((length, 3), dtype=np.float32)
    states[:, 0] = np.linspace(0.0, 1.0, length, dtype=np.float32)
    twists = np.zeros((length, 3), dtype=np.float32)
    commands = np.zeros((length, 3), dtype=np.float32)
    commands[:, 0] = 0.2
    maps = np.zeros((length, 1, 8, 8), dtype=np.float32)
    maps[:, :, 2:4, 2:4] = 0.75
    risks = np.zeros((length, 6), dtype=np.float32)
    risks[3:, 5] = 1.0
    return Episode(states, twists, commands, maps, risks, dt=0.1, metadata={})


def test_build_dataset_writes_tensorboard_dataset_summary(tmp_path):
    from hfdm.cli.build_dataset import build_dataset_from_config

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for idx in range(3):
        _episode(20).save(raw_dir / f"episode_{idx:03d}.npz")

    log_dir = tmp_path / "tb" / "dataset"
    info = build_dataset_from_config(
        {
            "seed": 1,
            "run_dir": str(tmp_path / "run"),
            "data": {
                "raw_dir": str(raw_dir),
                "dataset_dir": str(tmp_path / "dataset"),
                "num_train_episodes": 2,
                "history_len": 3,
                "horizon": 4,
                "stride": 1,
                "dt": 0.1,
                "risk_names": [
                    "collision",
                    "high_cost",
                    "stuck",
                    "tracking_failure",
                    "untraversable",
                    "any",
                ],
                "tensorboard": {
                    "enabled": True,
                    "log_dir": str(log_dir),
                    "num_samples": 2,
                },
            },
        }
    )

    assert info["tensorboard_log_dir"] == str(log_dir)
    assert list(log_dir.glob("events.out.tfevents.*"))

    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()

    assert "dataset/num_sequences_train" in accumulator.Tags()["scalars"]
    assert "dataset/num_episodes_train" in accumulator.Tags()["scalars"]
    assert "dataset/train/map_values" in accumulator.Tags()["histograms"]
    assert "dataset/train/local_maps" in accumulator.Tags()["images"]
