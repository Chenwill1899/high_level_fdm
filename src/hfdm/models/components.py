from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LeakyReLU(0.01)]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallMapEncoder(nn.Module):
    """Small CNN for local map patches."""

    def __init__(self, in_channels: int, embed_dim: int, dropout: float = 0.0):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.01),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.01),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.01),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.proj = MLP(128, [128], embed_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.cnn(x))


class HistoryEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size=state_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(history)
        return h[-1]


def sample_map_along_path(
    local_map: torch.Tensor,
    pose_xytheta: torch.Tensor,
    map_resolution: float,
    lateral_offsets_cells: list[int] | tuple[int, ...] = (0,),
) -> torch.Tensor:
    """Sample raw map channels along a nominal trajectory.

    local_map: [B, C, H, W], centered at robot. The first spatial dim is local x,
    second dim is local y in this repo's cube map convention.
    pose_xytheta: [B, N, 3] relative pose in meters/radians.

    Returns: [B, N, C * len(offsets)]
    """
    b, c, h, w = local_map.shape
    _, n, _ = pose_xytheta.shape
    x = pose_xytheta[..., 0]
    y = pose_xytheta[..., 1]
    theta = pose_xytheta[..., 2]
    samples = []
    for off in lateral_offsets_cells:
        offset_m = float(off) * map_resolution
        # lateral offset in robot-relative path frame
        xq = x - torch.sin(theta) * offset_m
        yq = y + torch.cos(theta) * offset_m
        # Convert meters to grid_sample normalized coordinates.
        # PyTorch grid is [x_norm_for_W, y_norm_for_H]. Here W corresponds local y, H corresponds local x.
        grid_w = yq / (map_resolution * (w / 2.0))
        grid_h = xq / (map_resolution * (h / 2.0))
        grid = torch.stack([grid_w, grid_h], dim=-1).view(b, n, 1, 2)
        val = F.grid_sample(local_map, grid, mode="bilinear", padding_mode="border", align_corners=False)
        # [B, C, N, 1] -> [B, N, C]
        samples.append(val.squeeze(-1).transpose(1, 2))
    return torch.cat(samples, dim=-1)
