from __future__ import annotations

import csv
import json

import numpy as np

from hfdm.data.sequence_dataset import FdmSequenceDataset, write_manifest


def _write_geomapping_episode(path, *, steps: int = 40) -> None:
    path.mkdir(parents=True)
    with (path / "odom.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["stamp", "rel_t", "x", "y", "yaw", "vx", "vy", "wz"],
        )
        writer.writeheader()
        for step in range(steps):
            t = step * 0.1
            writer.writerow(
                {
                    "stamp": t,
                    "rel_t": t,
                    "x": 0.05 * step,
                    "y": 0.02 * step,
                    "yaw": 0.01 * step,
                    "vx": 0.5,
                    "vy": 0.2,
                    "wz": 0.1,
                }
            )
    with (path / "cmd.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["stamp", "rel_t", "linear_x", "linear_y", "angular_z"],
        )
        writer.writeheader()
        for step in range(steps):
            t = step * 0.1
            writer.writerow(
                {
                    "stamp": t,
                    "rel_t": t,
                    "linear_x": 0.6,
                    "linear_y": 0.1,
                    "angular_z": 0.05,
                }
            )
    (path / "episode.json").write_text(
        json.dumps({"seed": 7, "episode_index": 0, "status": "success"}),
        encoding="utf-8",
    )

    size = 160
    costs = np.full((steps, size * size), 100.0, dtype=np.float32)
    np.savez_compressed(
        path / "local_costmap.npz",
        stamp=np.asarray([step * 0.1 for step in range(steps)], dtype=np.float64),
        origin=np.asarray([[-8.0, -8.0] for _ in range(steps)], dtype=np.float32),
        resolution=np.full((steps,), 0.1, dtype=np.float32),
        width=np.full((steps,), size, dtype=np.int32),
        height=np.full((steps,), size, dtype=np.int32),
        reward_cost=costs,
        height_layer=np.empty((steps, 0), dtype=np.float32),
        height_data=np.empty((steps, 0), dtype=np.float32),
        roughness=np.empty((steps, 0), dtype=np.float32),
        cost_map=np.empty((steps, 0), dtype=np.float32),
    )


def test_geomapping_episode_converter_outputs_h25_episode_and_dataset_sample(tmp_path):
    from hfdm.adapters.geomapping import convert_geomapping_episode

    raw_episode = tmp_path / "geomapping_episode"
    _write_geomapping_episode(raw_episode)

    episode = convert_geomapping_episode(raw_episode, map_size=64, dt=0.1, map_max_cost=100.0)

    assert episode.states.shape == (40, 3)
    assert episode.twists.shape == (40, 3)
    assert episode.commands.shape == (40, 3)
    assert episode.maps.shape == (40, 1, 64, 64)
    assert episode.risks.shape == (40, 6)
    assert np.all(episode.maps >= 0.0)
    assert np.all(episode.maps <= 1.0)
    assert episode.metadata["source"] == "geomapping_ros2"
    assert episode.metadata["map_channels"] == 1

    # The center cost exceeds all fixed thresholds, so collision/high/untraversable/any are set.
    assert np.all(episode.risks[:, 0] == 1.0)
    assert np.all(episode.risks[:, 1] == 1.0)
    assert np.all(episode.risks[:, 4] == 1.0)
    assert np.all(episode.risks[:, 5] == 1.0)

    dataset_dir = tmp_path / "dataset"
    train_path = dataset_dir / "train" / "episode_000.npz"
    episode.save(train_path)
    manifest = write_manifest(
        dataset_dir,
        [train_path],
        [train_path],
        {"history_len": 10, "horizon": 25, "dt": 0.1},
    )
    dataset = FdmSequenceDataset(manifest, "train", history_len=10, horizon=25)
    sample = dataset[0]

    assert sample["history"].shape == (10, 10)
    assert sample["local_map"].shape == (1, 64, 64)
    assert sample["actions"].shape == (25, 3)
    assert sample["target_pose"].shape == (25, 4)
    assert sample["target_risk"].shape == (25, 6)


def test_geomapping_converter_drops_stale_or_out_of_bounds_samples(tmp_path):
    from hfdm.adapters.geomapping import convert_geomapping_episode

    raw_episode = tmp_path / "geomapping_episode"
    _write_geomapping_episode(raw_episode, steps=8)
    np.savez_compressed(
        raw_episode / "local_costmap.npz",
        stamp=np.asarray([0.0], dtype=np.float64),
        origin=np.asarray([[100.0, 100.0]], dtype=np.float32),
        resolution=np.asarray([0.1], dtype=np.float32),
        width=np.asarray([20], dtype=np.int32),
        height=np.asarray([20], dtype=np.int32),
        reward_cost=np.zeros((1, 400), dtype=np.float32),
    )

    episode = convert_geomapping_episode(
        raw_episode,
        map_size=64,
        dt=0.1,
        map_max_age_s=0.05,
        map_max_cost=100.0,
    )

    assert len(episode.states) == 0
    assert episode.maps.shape == (0, 1, 64, 64)
