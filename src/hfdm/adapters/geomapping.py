from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hfdm.data.episode import Episode
from hfdm.data.risk_labeler import RiskLabeler, RiskLabelerConfig
from hfdm.data.schema import RISK_NAMES


@dataclass(frozen=True)
class GeomappingConversionConfig:
    map_size: int = 64
    dt: float = 0.1
    resample_to_dt: bool = False
    map_layer: str = "reward_cost"
    map_max_age_s: float = 0.75
    map_max_cost: float = 100.0
    collision_threshold: float = 0.95
    high_cost_threshold: float = 0.65
    untraversable_threshold: float = 0.85
    history_len: int = 10
    horizon: int = 25


def discover_geomapping_episode_dirs(root: str | Path) -> list[Path]:
    root = Path(root)
    if _is_geomapping_episode_dir(root):
        return [root]
    candidates = [p.parent for p in root.glob("**/episode.json")]
    return sorted({p for p in candidates if _is_geomapping_episode_dir(p)})


def convert_geomapping_episode(
    episode_dir: str | Path,
    *,
    map_size: int = 64,
    dt: float = 0.1,
    resample_to_dt: bool = False,
    map_layer: str = "reward_cost",
    map_max_age_s: float = 0.75,
    map_max_cost: float = 100.0,
    collision_threshold: float = 0.95,
    high_cost_threshold: float = 0.65,
    untraversable_threshold: float = 0.85,
) -> Episode:
    cfg = GeomappingConversionConfig(
        map_size=map_size,
        dt=dt,
        resample_to_dt=resample_to_dt,
        map_layer=map_layer,
        map_max_age_s=map_max_age_s,
        map_max_cost=map_max_cost,
        collision_threshold=collision_threshold,
        high_cost_threshold=high_cost_threshold,
        untraversable_threshold=untraversable_threshold,
    )
    episode_dir = Path(episode_dir)
    odom = _read_csv_columns(episode_dir / "odom.csv")
    commands = _read_csv_columns(episode_dir / "cmd.csv")
    map_npz = np.load(episode_dir / "local_costmap.npz", allow_pickle=False)
    episode_json = _load_json(episode_dir / "episode.json")

    odom_stamps = _time_column(odom)
    cmd_stamps = _time_column(commands)
    map_stamps = np.asarray(map_npz["stamp"], dtype=np.float64)
    cmd_values = _command_values(commands)
    reward_cost = np.asarray(map_npz[map_layer], dtype=np.float32)

    states: list[list[float]] = []
    twists: list[list[float]] = []
    sampled_commands: list[np.ndarray] = []
    maps: list[np.ndarray] = []
    local_costs: list[float] = []
    dropped_stale = 0
    dropped_bounds = 0

    sample_stamps = _resample_stamps(odom_stamps, cfg.dt) if cfg.resample_to_dt else odom_stamps

    for index, stamp in enumerate(sample_stamps):
        map_index = _nearest_index(map_stamps, stamp)
        if map_index is None or abs(float(map_stamps[map_index]) - float(stamp)) > cfg.map_max_age_s:
            dropped_stale += 1
            continue
        if cfg.resample_to_dt:
            pose, twist = _interpolate_odom_sample(odom, odom_stamps, float(stamp))
        else:
            pose = np.asarray(
                [odom["x"][index], odom["y"][index], odom["yaw"][index]],
                dtype=np.float32,
            )
            twist = np.asarray(
                [odom["vx"][index], odom["vy"][index], odom["wz"][index]],
                dtype=np.float32,
            )
        patch = _sample_robot_centered_patch(
            reward_cost[map_index],
            width=int(np.asarray(map_npz["width"])[map_index]),
            height=int(np.asarray(map_npz["height"])[map_index]),
            origin=np.asarray(map_npz["origin"], dtype=np.float32)[map_index],
            resolution=float(np.asarray(map_npz["resolution"], dtype=np.float32)[map_index]),
            pose=pose,
            map_size=cfg.map_size,
            map_max_cost=cfg.map_max_cost,
        )
        if patch is None:
            dropped_bounds += 1
            continue
        cmd_index = _previous_or_first_index(cmd_stamps, stamp)
        states.append([float(pose[0]), float(pose[1]), float(pose[2])])
        twists.append([float(twist[0]), float(twist[1]), float(twist[2])])
        sampled_commands.append(cmd_values[cmd_index])
        maps.append(patch[None, :, :])
        local_costs.append(float(patch[cfg.map_size // 2, cfg.map_size // 2]))

    states_arr = np.asarray(states, dtype=np.float32).reshape(-1, 3)
    twists_arr = np.asarray(twists, dtype=np.float32).reshape(-1, 3)
    commands_arr = np.asarray(sampled_commands, dtype=np.float32).reshape(-1, 3)
    maps_arr = np.asarray(maps, dtype=np.float32).reshape(-1, 1, cfg.map_size, cfg.map_size)
    local_cost_arr = np.asarray(local_costs, dtype=np.float32).reshape(-1)
    risks_arr = _derive_risks(
        states_arr,
        twists_arr,
        commands_arr,
        local_cost_arr,
        dt=cfg.dt,
        collision_threshold=cfg.collision_threshold,
        high_cost_threshold=cfg.high_cost_threshold,
        untraversable_threshold=cfg.untraversable_threshold,
    )

    metadata = {
        "source": "geomapping_ros2",
        "episode_dir": str(episode_dir),
        "episode": episode_json,
        "map_layer": cfg.map_layer,
        "map_size": cfg.map_size,
        "map_channels": 1,
        "map_max_cost": cfg.map_max_cost,
        "risk_names": list(RISK_NAMES),
        "input_odom_samples": int(len(odom_stamps)),
        "sampled_odom_samples": int(len(sample_stamps)),
        "resample_to_dt": bool(cfg.resample_to_dt),
        "valid_samples": int(len(states_arr)),
        "dropped_stale_samples": int(dropped_stale),
        "dropped_out_of_bounds_samples": int(dropped_bounds),
    }
    return Episode(
        states=states_arr,
        twists=twists_arr,
        commands=commands_arr,
        maps=maps_arr,
        risks=risks_arr,
        dt=cfg.dt,
        metadata=metadata,
    )


def convert_geomapping_dataset(
    input_root: str | Path,
    output_dir: str | Path,
    *,
    config: GeomappingConversionConfig | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    cfg = config or GeomappingConversionConfig()
    episode_dirs = discover_geomapping_episode_dirs(input_root)
    if limit is not None:
        episode_dirs = episode_dirs[: int(limit)]
    output_dir = Path(output_dir)
    summary: dict[str, Any] = {
        "input_root": str(input_root),
        "output_dir": str(output_dir),
        "dry_run": bool(dry_run),
        "episodes_found": len(episode_dirs),
        "episodes_converted": 0,
        "valid_samples": 0,
        "windows": 0,
        "skipped_empty": 0,
        "files": [],
    }
    for out_index, episode_dir in enumerate(episode_dirs):
        episode = convert_geomapping_episode(
            episode_dir,
            map_size=cfg.map_size,
            dt=cfg.dt,
            resample_to_dt=cfg.resample_to_dt,
            map_layer=cfg.map_layer,
            map_max_age_s=cfg.map_max_age_s,
            map_max_cost=cfg.map_max_cost,
            collision_threshold=cfg.collision_threshold,
            high_cost_threshold=cfg.high_cost_threshold,
            untraversable_threshold=cfg.untraversable_threshold,
        )
        samples = int(len(episode.states))
        if samples == 0:
            summary["skipped_empty"] += 1
            continue
        windows = max(0, samples - cfg.history_len - cfg.horizon)
        summary["episodes_converted"] += 1
        summary["valid_samples"] += samples
        summary["windows"] += windows
        out_path = output_dir / f"episode_{out_index:06d}.npz"
        summary["files"].append({"source": str(episode_dir), "output": str(out_path), "samples": samples, "windows": windows})
        if not dry_run:
            episode.save(out_path)
    return summary


def _is_geomapping_episode_dir(path: Path) -> bool:
    return all((path / name).exists() for name in ("odom.csv", "cmd.csv", "episode.json", "local_costmap.npz"))


def _read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path} contains no rows")
    columns: dict[str, list[float]] = {key: [] for key in rows[0]}
    for row in rows:
        for key, value in row.items():
            columns[key].append(float(value))
    return {key: np.asarray(value, dtype=np.float64) for key, value in columns.items()}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _time_column(columns: dict[str, np.ndarray]) -> np.ndarray:
    if "stamp" in columns:
        return np.asarray(columns["stamp"], dtype=np.float64)
    if "rel_t" in columns:
        return np.asarray(columns["rel_t"], dtype=np.float64)
    raise KeyError("CSV must contain stamp or rel_t")


def _resample_stamps(stamps: np.ndarray, dt: float) -> np.ndarray:
    stamps = np.asarray(stamps, dtype=np.float64)
    if stamps.size <= 1 or dt <= 0.0:
        return stamps
    start = float(stamps[0])
    stop = float(stamps[-1])
    count = int(np.floor((stop - start) / float(dt))) + 1
    if count <= 1:
        return stamps[:1]
    return (start + np.arange(count, dtype=np.float64) * float(dt)).astype(np.float64)


def _interpolate_odom_sample(
    odom: dict[str, np.ndarray],
    stamps: np.ndarray,
    stamp: float,
) -> tuple[np.ndarray, np.ndarray]:
    yaw_unwrapped = np.unwrap(np.asarray(odom["yaw"], dtype=np.float64))
    pose = np.asarray(
        [
            np.interp(stamp, stamps, odom["x"]),
            np.interp(stamp, stamps, odom["y"]),
            (np.interp(stamp, stamps, yaw_unwrapped) + np.pi) % (2.0 * np.pi) - np.pi,
        ],
        dtype=np.float32,
    )
    twist = np.asarray(
        [
            np.interp(stamp, stamps, odom["vx"]),
            np.interp(stamp, stamps, odom["vy"]),
            np.interp(stamp, stamps, odom["wz"]),
        ],
        dtype=np.float32,
    )
    return pose, twist


def _command_values(columns: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack(
        [
            np.asarray(columns["linear_x"], dtype=np.float32),
            np.asarray(columns["linear_y"], dtype=np.float32),
            np.asarray(columns["angular_z"], dtype=np.float32),
        ],
        axis=1,
    )


def _nearest_index(values: np.ndarray, query: float) -> int | None:
    if values.size == 0:
        return None
    insert = int(np.searchsorted(values, query))
    candidates = []
    if insert < values.size:
        candidates.append(insert)
    if insert > 0:
        candidates.append(insert - 1)
    return min(candidates, key=lambda idx: abs(float(values[idx]) - float(query)))


def _previous_or_first_index(values: np.ndarray, query: float) -> int:
    if values.size == 0:
        raise ValueError("cmd.csv contains no command samples")
    index = int(np.searchsorted(values, query, side="right")) - 1
    return max(0, min(index, values.size - 1))


def _sample_robot_centered_patch(
    flat_cost: np.ndarray,
    *,
    width: int,
    height: int,
    origin: np.ndarray,
    resolution: float,
    pose: np.ndarray,
    map_size: int,
    map_max_cost: float,
) -> np.ndarray | None:
    if resolution <= 0.0 or width <= 0 or height <= 0:
        return None
    grid = np.asarray(flat_cost, dtype=np.float32).reshape(height, width)
    center = map_size // 2
    cells = np.arange(map_size, dtype=np.float32) - float(center)
    local_x, local_y = np.meshgrid(cells * resolution, cells * resolution, indexing="ij")
    yaw = float(pose[2])
    cos_yaw = float(np.cos(yaw))
    sin_yaw = float(np.sin(yaw))
    world_x = float(pose[0]) + cos_yaw * local_x - sin_yaw * local_y
    world_y = float(pose[1]) + sin_yaw * local_x + cos_yaw * local_y
    ix = np.floor((world_x - float(origin[0])) / resolution).astype(np.int64)
    iy = np.floor((world_y - float(origin[1])) / resolution).astype(np.int64)
    valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    if not bool(np.all(valid)):
        return None
    patch = grid[iy, ix]
    return (np.clip(patch, 0.0, max(map_max_cost, 1e-6)) / max(map_max_cost, 1e-6)).astype(np.float32)


def _derive_risks(
    states: np.ndarray,
    twists: np.ndarray,
    commands: np.ndarray,
    local_cost: np.ndarray,
    *,
    dt: float,
    collision_threshold: float,
    high_cost_threshold: float,
    untraversable_threshold: float,
) -> np.ndarray:
    if len(states) == 0:
        return np.zeros((0, len(RISK_NAMES)), dtype=np.float32)
    collision = local_cost >= collision_threshold
    high_cost = local_cost >= high_cost_threshold
    untraversable = local_cost >= untraversable_threshold
    labeler = RiskLabeler(
        RiskLabelerConfig(
            high_cost_threshold=high_cost_threshold,
            stuck_window=max(1, int(round(0.8 / max(float(dt), 1e-6)))),
        )
    )
    risks = labeler.label_episode(
        collision=collision,
        local_cost=local_cost,
        commands=commands,
        twists=twists,
        states=states,
        untraversable=untraversable,
    )
    risks[:, 0] = collision.astype(np.float32)
    risks[:, 1] = high_cost.astype(np.float32)
    risks[:, 4] = untraversable.astype(np.float32)
    risks[:, 5] = np.max(risks[:, :5], axis=-1)
    return risks.astype(np.float32)
