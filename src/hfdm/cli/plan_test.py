from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from hfdm.common.config import add_config_arg, ensure_dir, load_config, resolve_device, seed_everything
from hfdm.common.se2 import pose_to_sincos_np, relative_pose_np
from hfdm.envs.cube2d import Cube2DConfig, Cube2DEnv
from hfdm.models.high_level_fdm import build_model
from hfdm.planning.mppi import MppiConfig, MppiPlanner
from hfdm.planning.rollout_model import ConstantVelocityRollout, LearnedFdmRollout


def make_history(buffer: deque, origin: np.ndarray) -> torch.Tensor:
    states = np.asarray([b["state"] for b in buffer], dtype=np.float32)
    twists = np.asarray([b["twist"] for b in buffer], dtype=np.float32)
    cmds = np.asarray([b["prev_cmd"] for b in buffer], dtype=np.float32)
    rel = pose_to_sincos_np(relative_pose_np(origin, states))
    hist = np.concatenate([rel, twists, cmds], axis=-1)
    return torch.from_numpy(hist.astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MPPI planning test in cube environment.")
    add_config_arg(parser)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--rollout", choices=["learned", "constant"], default="learned")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 0)))
    device = resolve_device(cfg["train"].get("device", "auto"))

    env_cfg = Cube2DConfig(
        dt=cfg["data"]["dt"],
        world_size=cfg["collect"].get("world_size", 8.0),
        map_size=cfg["collect"].get("map_size", 64),
        map_resolution=cfg["collect"].get("map_resolution", 0.1),
        num_obstacles=cfg["collect"].get("num_obstacles", 10),
        robot_radius=cfg["collect"].get("robot_radius", 0.25),
        action_min=tuple(cfg["collect"].get("action_min")),
        action_max=tuple(cfg["collect"].get("action_max")),
        seed=int(cfg.get("seed", 0)) + 999,
    )
    env = Cube2DEnv(env_cfg)
    start = np.asarray(cfg["planner"].get("start", [-3, -3, 0]), dtype=np.float32)
    goal = torch.tensor(cfg["planner"].get("goal", [3, 3, 0]), dtype=torch.float32)
    obs = env.set_state_keep_map(start)
    history_len = int(cfg["data"]["history_len"])
    buffer = deque([obs] * history_len, maxlen=history_len)

    if args.rollout == "learned":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for learned rollout")
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model = build_model(ckpt.get("model_cfg", cfg["model"])).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        rollout_model = LearnedFdmRollout(model)
    else:
        rollout_model = ConstantVelocityRollout(dt=cfg["planner"]["dt"], risk_dim=cfg["model"]["risk_dim"])

    p = cfg["planner"]
    planner = MppiPlanner(
        MppiConfig(
            num_samples=p["num_samples"],
            horizon=p["horizon"],
            dt=p["dt"],
            iterations=p["iterations"],
            temperature=p["temperature"],
            action_min=p["action_min"],
            action_max=p["action_max"],
            noise_std=p["noise_std"],
            noise_beta=p["noise_beta"],
            goal_weight=p["goal_weight"],
            risk_weight=p["risk_weight"],
            terminal_heading_weight=p.get("terminal_heading_weight", 0.0),
            action_rate_weight=p.get("action_rate_weight", 0.0),
            risk_threshold=p.get("risk_threshold", 0.45),
        ),
        rollout_model,
        device,
    )

    traj = [env.state.copy()]
    success = False
    collided = False
    for step in range(int(p.get("max_steps", 160))):
        current = env.state.copy()
        hist = make_history(buffer, current)
        local_map = torch.from_numpy(obs["map"].astype(np.float32))
        rel_goal_np = relative_pose_np(current, goal.numpy())
        rel_goal = torch.from_numpy(rel_goal_np.astype(np.float32))
        cmd, info = planner.plan(hist, local_map, rel_goal)
        obs = env.step(cmd.detach().cpu().numpy())
        buffer.append(obs)
        traj.append(env.state.copy())
        if obs["collision"]:
            collided = True
            break
        if np.linalg.norm(env.state[:2] - goal.numpy()[:2]) < float(p.get("goal_tolerance", 0.35)):
            success = True
            break
    traj_np = np.asarray(traj)
    print(f"success={success} collided={collided} steps={len(traj_np)} final_dist={np.linalg.norm(traj_np[-1,:2]-goal.numpy()[:2]):.3f}")

    out_dir = ensure_dir(Path(cfg["run_dir"]) / "plan_test")
    fig, ax = plt.subplots(figsize=(6, 6))
    # Visualize obstacles.
    for ox, oy, rr in env.obstacles:
        circ = plt.Circle((ox, oy), rr + env.cfg.robot_radius, fill=False)
        ax.add_patch(circ)
    ax.plot(traj_np[:, 0], traj_np[:, 1], label="executed")
    ax.scatter([start[0]], [start[1]], marker="o", label="start")
    ax.scatter([goal[0]], [goal[1]], marker="x", label="goal")
    ax.set_aspect("equal")
    ax.set_title(f"MPPI {args.rollout}: success={success}, collided={collided}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"plan_{args.rollout}.png", dpi=160)
    print(f"saved plot to {out_dir / f'plan_{args.rollout}.png'}")


if __name__ == "__main__":
    main()
