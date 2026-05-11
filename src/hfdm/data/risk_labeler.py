from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfdm.data.schema import RISK_NAMES


@dataclass
class RiskLabelerConfig:
    high_cost_threshold: float = 0.65
    tracking_error_threshold: float = 0.55
    min_command_norm_for_stuck: float = 0.18
    stuck_displacement_threshold: float = 0.03
    stuck_window: int = 8


class RiskLabeler:
    """Generic risk label helper.

    Simulators may provide direct collision flags. Other risks can be derived from
    command tracking, local-map cost, and progress over a short window.
    """

    def __init__(self, cfg: RiskLabelerConfig | None = None):
        self.cfg = cfg or RiskLabelerConfig()
        self.risk_names = RISK_NAMES

    def label_episode(
        self,
        collision: np.ndarray,
        local_cost: np.ndarray,
        commands: np.ndarray,
        twists: np.ndarray,
        states: np.ndarray,
        untraversable: np.ndarray | None = None,
    ) -> np.ndarray:
        t = len(states)
        risks = np.zeros((t, len(self.risk_names)), dtype=np.float32)
        risks[:, 0] = collision.astype(np.float32)
        risks[:, 1] = (local_cost > self.cfg.high_cost_threshold).astype(np.float32)

        cmd_norm = np.linalg.norm(commands[:, :2], axis=-1) + 0.2 * np.abs(commands[:, 2])
        vel_err = np.linalg.norm(commands - twists, axis=-1) / (np.linalg.norm(commands, axis=-1) + 0.2)
        risks[:, 3] = ((cmd_norm > self.cfg.min_command_norm_for_stuck) & (vel_err > self.cfg.tracking_error_threshold)).astype(np.float32)

        stuck = np.zeros(t, dtype=bool)
        w = self.cfg.stuck_window
        for i in range(w, t):
            disp = np.linalg.norm(states[i, :2] - states[i - w, :2])
            mean_cmd = float(np.mean(cmd_norm[i - w : i]))
            stuck[i] = mean_cmd > self.cfg.min_command_norm_for_stuck and disp < self.cfg.stuck_displacement_threshold
        risks[:, 2] = stuck.astype(np.float32)

        if untraversable is not None:
            risks[:, 4] = untraversable.astype(np.float32)
        else:
            risks[:, 4] = np.maximum(risks[:, 1], risks[:, 2])

        risks[:, 5] = np.max(risks[:, :5], axis=-1)
        return risks
