from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfdm.common.se2 import wrap_angle_np
from hfdm.data.episode import Episode
from hfdm.data.risk_labeler import RiskLabeler, RiskLabelerConfig
from hfdm.data.schema import RISK_NAMES


@dataclass
class Cube2DConfig:
    dt: float = 0.1
    world_size: float = 8.0
    map_size: int = 64
    map_resolution: float = 0.10
    num_obstacles: int = 10
    robot_radius: float = 0.25
    action_min: tuple[float, float, float] = (-0.8, -0.45, -1.2)
    action_max: tuple[float, float, float] = (0.8, 0.45, 1.2)
    command_alpha: float = 0.65
    high_cost_distance: float = 0.55
    seed: int = 0


class Cube2DEnv:
    """A small closed-loop high-level simulator.

    This is intentionally not a perfect single-integrator. It includes command lag,
    obstacle slowdown, collision stopping, and tracking degradation near high-cost
    cells, so an FDM has something meaningful to learn.
    """

    def __init__(self, cfg: Cube2DConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.state = np.zeros(3, dtype=np.float32)
        self.twist = np.zeros(3, dtype=np.float32)
        self.prev_cmd = np.zeros(3, dtype=np.float32)
        self.obstacles: list[tuple[float, float, float]] = []
        self.reset()

    def reset(self, state: np.ndarray | None = None) -> dict:
        self.obstacles = self._sample_obstacles()
        if state is None:
            self.state = np.array([
                self.rng.uniform(-self.cfg.world_size * 0.35, self.cfg.world_size * 0.35),
                self.rng.uniform(-self.cfg.world_size * 0.35, self.cfg.world_size * 0.35),
                self.rng.uniform(-np.pi, np.pi),
            ], dtype=np.float32)
            # Avoid resetting inside an obstacle.
            for _ in range(100):
                if not self._in_collision(self.state):
                    break
                self.state[:2] = self.rng.uniform(-self.cfg.world_size * 0.35, self.cfg.world_size * 0.35, size=2)
        else:
            self.state = state.astype(np.float32).copy()
        self.twist[:] = 0.0
        self.prev_cmd[:] = 0.0
        return self.observe()

    def set_state_keep_map(self, state: np.ndarray) -> dict:
        self.state = state.astype(np.float32).copy()
        self.twist[:] = 0.0
        self.prev_cmd[:] = 0.0
        return self.observe()

    def _sample_obstacles(self) -> list[tuple[float, float, float]]:
        obs = []
        for _ in range(self.cfg.num_obstacles):
            x = self.rng.uniform(-self.cfg.world_size / 2 + 0.6, self.cfg.world_size / 2 - 0.6)
            y = self.rng.uniform(-self.cfg.world_size / 2 + 0.6, self.cfg.world_size / 2 - 0.6)
            r = self.rng.uniform(0.18, 0.55)
            obs.append((float(x), float(y), float(r)))
        return obs

    def _nearest_obstacle_dist(self, xy: np.ndarray) -> float:
        d = self.cfg.world_size
        for ox, oy, rr in self.obstacles:
            d = min(d, float(np.linalg.norm(xy - np.array([ox, oy])) - rr))
        return d

    def _in_collision(self, pose: np.ndarray) -> bool:
        return self._nearest_obstacle_dist(pose[:2]) < self.cfg.robot_radius

    def local_map(self) -> tuple[np.ndarray, float]:
        size = self.cfg.map_size
        res = self.cfg.map_resolution
        half = size // 2
        xs = (np.arange(size) - half + 0.5) * res
        ys = (np.arange(size) - half + 0.5) * res
        grid_y, grid_x = np.meshgrid(ys, xs)  # grid_x forward, grid_y left
        c = np.cos(self.state[2])
        s = np.sin(self.state[2])
        world_x = self.state[0] + c * grid_x - s * grid_y
        world_y = self.state[1] + s * grid_x + c * grid_y

        occ = np.zeros((size, size), dtype=np.float32)
        cost = np.zeros_like(occ)
        for ox, oy, rr in self.obstacles:
            dist = np.sqrt((world_x - ox) ** 2 + (world_y - oy) ** 2) - rr
            occ = np.maximum(occ, (dist < self.cfg.robot_radius).astype(np.float32))
            cost = np.maximum(cost, np.clip(1.0 - dist / self.cfg.high_cost_distance, 0.0, 1.0))

        out_of_world = (np.abs(world_x) > self.cfg.world_size / 2) | (np.abs(world_y) > self.cfg.world_size / 2)
        unknown = out_of_world.astype(np.float32)
        occ = np.maximum(occ, unknown)
        cost = np.maximum(cost, unknown)
        local_cost = float(cost[half - 2 : half + 3, half - 2 : half + 3].mean())
        return np.stack([occ, cost, unknown], axis=0), local_cost

    def observe(self) -> dict:
        local_map, local_cost = self.local_map()
        return {
            "state": self.state.copy(),
            "twist": self.twist.copy(),
            "prev_cmd": self.prev_cmd.copy(),
            "map": local_map,
            "local_cost": local_cost,
            "collision": self._in_collision(self.state),
        }

    def step(self, command: np.ndarray) -> dict:
        command = np.asarray(command, dtype=np.float32)
        command = np.clip(command, np.array(self.cfg.action_min), np.array(self.cfg.action_max)).astype(np.float32)

        dist = self._nearest_obstacle_dist(self.state[:2])
        slowdown = np.clip((dist - self.cfg.robot_radius) / self.cfg.high_cost_distance, 0.0, 1.0)
        # Close obstacles and high-cost cells degrade lateral/yaw tracking more than forward tracking.
        target_twist = command.copy()
        target_twist[0] *= 0.55 + 0.45 * slowdown
        target_twist[1] *= 0.30 + 0.70 * slowdown
        target_twist[2] *= 0.40 + 0.60 * slowdown
        self.twist = (1.0 - self.cfg.command_alpha) * self.twist + self.cfg.command_alpha * target_twist

        if self._in_collision(self.state):
            self.twist[:] = 0.0

        c = np.cos(self.state[2])
        s = np.sin(self.state[2])
        vx, vy, wz = self.twist
        self.state[0] += (c * vx - s * vy) * self.cfg.dt
        self.state[1] += (s * vx + c * vy) * self.cfg.dt
        self.state[2] = wrap_angle_np(self.state[2] + wz * self.cfg.dt)

        collided = self._in_collision(self.state)
        if collided:
            self.twist[:] = 0.0
        self.prev_cmd = command
        obs = self.observe()
        obs["collision"] = collided
        obs["command"] = command.copy()
        return obs

    def collect_episode(self, steps: int, command_beta: float, command_noise_std: np.ndarray) -> Episode:
        self.reset()
        labeler = RiskLabeler(RiskLabelerConfig(stuck_window=8))
        states = []
        twists = []
        commands = []
        maps = []
        collisions = []
        costs = []
        cmd = np.zeros(3, dtype=np.float32)
        for _ in range(steps):
            noise = self.rng.normal(0.0, command_noise_std).astype(np.float32)
            cmd = command_beta * cmd + (1.0 - command_beta) * noise * 4.0
            cmd = np.clip(cmd, np.array(self.cfg.action_min), np.array(self.cfg.action_max)).astype(np.float32)
            obs = self.step(cmd)
            states.append(obs["state"])
            twists.append(obs["twist"])
            commands.append(cmd.copy())
            maps.append(obs["map"])
            collisions.append(obs["collision"])
            costs.append(obs["local_cost"])
        states_np = np.asarray(states, dtype=np.float32)
        twists_np = np.asarray(twists, dtype=np.float32)
        commands_np = np.asarray(commands, dtype=np.float32)
        maps_np = np.asarray(maps, dtype=np.float32)
        risks_np = labeler.label_episode(
            collision=np.asarray(collisions),
            local_cost=np.asarray(costs),
            commands=commands_np,
            twists=twists_np,
            states=states_np,
        )
        return Episode(
            states=states_np,
            twists=twists_np,
            commands=commands_np,
            maps=maps_np,
            risks=risks_np,
            dt=self.cfg.dt,
            metadata={"env": "cube2d", "risk_names": RISK_NAMES},
        )
