# High-Level FDM

This repository is a framework for a high-level learned Forward Dynamics Model (FDM) used as the rollout model and learned risk constraint inside MPPI.

The central contract is:

```text
Input:
  H_t              history state window, shape [B, H, state_dim]
  E_t              current local map patch, shape [B, C_map, H_map, W_map]
  U_{t:t+N-1}      candidate high-level velocity sequence, shape [B, N, 3]

Output:
  P_hat            future relative trajectory, shape [B, N, pose_dim]
  R_hat            per-step risk probabilities, shape [B, N, risk_dim]
```

Default action is `[vx, vy, wz]`. Default pose output is `[x, y, sin(theta), cos(theta)]` in the robot base frame at the query time.

## Quick start: cube MVP

```bash
pip install -e .

# 1) Collect synthetic cube rollouts.
hfdm-collect --config configs/experiments/cube_mvp.yaml

# 2) Build dataset manifest and normalization stats.
hfdm-build-dataset --config configs/experiments/cube_mvp.yaml

# 3) Train the FDM.
hfdm-train --config configs/experiments/cube_mvp.yaml

# 4) Evaluate dynamics and risk prediction.
hfdm-evaluate --config configs/experiments/cube_mvp.yaml --checkpoint runs/cube_mvp/checkpoints/best.pt

# 5) Test MPPI with learned rollout.
hfdm-plan-test --config configs/experiments/cube_mvp.yaml --checkpoint runs/cube_mvp/checkpoints/best.pt
```

A convenience script is also provided:

```bash
bash scripts/run_cube_pipeline.sh
```

## Repository map

- `src/hfdm/data`: episode schema, replay-style sequence dataset, risk labeling, normalization.
- `src/hfdm/envs`: cube/simple robot simulator and local map generation.
- `src/hfdm/models`: high-level FDM network. The default model is a path-conditioned residual-twist GRU.
- `src/hfdm/losses`: pose loss, risk loss, stop-after-failure loss.
- `src/hfdm/training`: trainer and checkpointing.
- `src/hfdm/evaluation`: prediction, calibration, risk, planner metrics.
- `src/hfdm/planning`: MPPI, action samplers, learned rollout wrapper, simple goal+risk rewards.
- `src/hfdm/adapters`: placeholders for IsaacLab and ROS2 integration.

## Design notes

1. The core model is independent of IsaacLab, ROS, and any specific robot.
2. Data adapters convert cube, simulator, and real robot logs into the same episode schema.
3. MPPI accesses the model only through `LearnedFdmRollout.rollout(context, action_sequences)`.
4. Risk is multi-head by default: collision, high_cost, stuck, tracking_failure, untraversable, any.
5. The planner can progressively disable hand-written costs and rely on terminal goal reward plus learned risk.

## Coordinate convention

- Robot frame at query time is the prediction frame.
- `x` is forward, `y` is left, yaw is counter-clockwise.
- Local map patch is centered on the robot at query time.
- Future poses are relative to the query frame.

## Adapter roadmap

- `adapters/isaaclab`: collect `(state, command, map, risk)` from IsaacLab or another simulator running the black-box locomotion policy.
- `adapters/ros2`: subscribe to odometry, local map, command history, and goal; publish `cmd_vel` and debug trajectory topics.
