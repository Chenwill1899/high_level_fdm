from __future__ import annotations

from dataclasses import dataclass
from typing import Any


RISK_NAMES = ["collision", "high_cost", "stuck", "tracking_failure", "untraversable", "any"]


@dataclass(frozen=True)
class EpisodeSchema:
    """Episode-level arrays saved as .npz.

    Required keys:
      states:   [T, 3] world pose [x, y, yaw]
      twists:   [T, 3] measured body twist [vx, vy, wz]
      commands: [T, 3] high-level command sent to black-box locomotion policy
      maps:     [T, C, Hm, Wm] local map patch at each time
      risks:    [T, K] per-step risk labels; K follows RISK_NAMES by default
    """

    state_dim: int = 3
    twist_dim: int = 3
    command_dim: int = 3
    pose_dim: int = 4
    risk_names: tuple[str, ...] = tuple(RISK_NAMES)

    def as_metadata(self) -> dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "twist_dim": self.twist_dim,
            "command_dim": self.command_dim,
            "pose_dim": self.pose_dim,
            "risk_names": list(self.risk_names),
        }
