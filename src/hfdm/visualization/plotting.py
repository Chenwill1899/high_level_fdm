from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_pose_rollout(pred_xy: np.ndarray, target_xy: np.ndarray, path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(pred_xy[:, 0], pred_xy[:, 1], label="pred")
    ax.plot(target_xy[:, 0], target_xy[:, 1], label="target")
    ax.set_aspect("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
