from __future__ import annotations

import numpy as np
import torch


class TimeCorrelatedGaussianSampler:
    def __init__(
        self,
        horizon: int,
        action_min: list[float],
        action_max: list[float],
        noise_std: list[float],
        beta: float = 0.85,
        seed: int = 0,
    ):
        self.horizon = horizon
        self.action_min = torch.tensor(action_min, dtype=torch.float32)
        self.action_max = torch.tensor(action_max, dtype=torch.float32)
        self.noise_std = torch.tensor(noise_std, dtype=torch.float32)
        self.beta = float(beta)
        self.rng = np.random.default_rng(seed)

    def sample(self, mean: torch.Tensor, num_samples: int, device: torch.device) -> torch.Tensor:
        noise = torch.zeros(num_samples, self.horizon, mean.shape[-1], device=device)
        std = self.noise_std.to(device)
        eps = torch.randn(num_samples, self.horizon, mean.shape[-1], device=device) * std
        noise[:, 0] = eps[:, 0]
        for k in range(1, self.horizon):
            noise[:, k] = self.beta * noise[:, k - 1] + (1.0 - self.beta) * eps[:, k]
        actions = mean.unsqueeze(0).to(device) + noise
        amin = self.action_min.to(device).view(1, 1, -1)
        amax = self.action_max.to(device).view(1, 1, -1)
        return torch.maximum(torch.minimum(actions, amax), amin)
