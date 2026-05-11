#!/usr/bin/env bash
set -euo pipefail
hfdm-collect --config configs/experiments/cube_mvp.yaml
hfdm-build-dataset --config configs/experiments/cube_mvp.yaml
hfdm-train --config configs/experiments/cube_mvp.yaml
hfdm-evaluate --config configs/experiments/cube_mvp.yaml --checkpoint runs/cube_mvp/checkpoints/best.pt
hfdm-plan-test --config configs/experiments/cube_mvp.yaml --checkpoint runs/cube_mvp/checkpoints/best.pt
