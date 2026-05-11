from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from hfdm.common.se2 import integrate_twist_torch, pose_xytheta_to_sincos_torch
from hfdm.common.typing import FdmOutput
from hfdm.models.components import HistoryEncoder, MLP, SmallMapEncoder, sample_map_along_path


@dataclass
class FdmModelConfig:
    state_dim: int = 10
    action_dim: int = 3
    pose_dim: int = 4
    risk_dim: int = 6
    map_channels: int = 3
    map_size: int = 64
    map_resolution: float = 0.10
    dt: float = 0.1
    hidden_dim: int = 128
    history_gru_layers: int = 1
    decoder_gru_layers: int = 2
    action_embed_dim: int = 32
    map_embed_dim: int = 128
    path_sample_radius_cells: tuple[int, ...] = (0, 2, -2)
    dropout: float = 0.1

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "FdmModelConfig":
        d = dict(d)
        d.pop("name", None)
        if "path_sample_radius_cells" in d:
            d["path_sample_radius_cells"] = tuple(d["path_sample_radius_cells"])
        return FdmModelConfig(**d)


class HighLevelFDM(nn.Module):
    """Path-conditioned residual-twist recurrent FDM.

    The model predicts an applied twist correction `delta_twist` for each future
    command and integrates the corrected twist into relative SE(2) poses. Risk is
    predicted per horizon step with a multi-risk head.
    """

    def __init__(self, cfg: FdmModelConfig):
        super().__init__()
        self.cfg = cfg
        self.history_encoder = HistoryEncoder(
            cfg.state_dim, cfg.hidden_dim, cfg.history_gru_layers, cfg.dropout
        )
        self.map_encoder = SmallMapEncoder(cfg.map_channels, cfg.map_embed_dim, cfg.dropout)
        self.action_encoder = MLP(cfg.action_dim, [cfg.action_embed_dim], cfg.action_embed_dim, cfg.dropout)
        path_feat_dim = cfg.map_channels * len(cfg.path_sample_radius_cells)
        decoder_in_dim = cfg.action_embed_dim + cfg.hidden_dim + cfg.map_embed_dim + path_feat_dim
        self.decoder = nn.GRU(
            input_size=decoder_in_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.decoder_gru_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.decoder_gru_layers > 1 else 0.0,
        )
        self.delta_twist_head = MLP(cfg.hidden_dim, [128, 64], cfg.action_dim, cfg.dropout)
        self.risk_head = MLP(cfg.hidden_dim, [128, 64], cfg.risk_dim, cfg.dropout)
        self.delta_scale = nn.Parameter(torch.tensor([0.5, 0.5, 0.8], dtype=torch.float32))

    def forward(self, history: torch.Tensor, local_map: torch.Tensor, actions: torch.Tensor) -> FdmOutput:
        """Forward pass.

        Args:
            history: [B, H, state_dim]
            local_map: [B, C, Hm, Wm]
            actions: [B, N, 3]
        """
        b, n, _ = actions.shape
        z_hist = self.history_encoder(history)
        z_map = self.map_encoder(local_map)

        nominal_xytheta = integrate_twist_torch(actions, self.cfg.dt)
        path_feat = sample_map_along_path(
            local_map,
            nominal_xytheta,
            self.cfg.map_resolution,
            self.cfg.path_sample_radius_cells,
        )
        a_emb = self.action_encoder(actions.reshape(b * n, -1)).reshape(b, n, -1)
        z_hist_seq = z_hist[:, None, :].expand(-1, n, -1)
        z_map_seq = z_map[:, None, :].expand(-1, n, -1)
        dec_in = torch.cat([a_emb, z_hist_seq, z_map_seq, path_feat], dim=-1)
        dec_out, _ = self.decoder(dec_in)
        delta = torch.tanh(self.delta_twist_head(dec_out)) * self.delta_scale.view(1, 1, -1)
        applied_twist = actions + delta
        pose_xytheta = integrate_twist_torch(applied_twist, self.cfg.dt)
        pose = pose_xytheta_to_sincos_torch(pose_xytheta)
        risk_logits = self.risk_head(dec_out)
        return FdmOutput(pose=pose, risk_logits=risk_logits, applied_twist=applied_twist)

    @torch.no_grad()
    def rollout_single_context(
        self,
        history: torch.Tensor,
        local_map: torch.Tensor,
        action_sequences: torch.Tensor,
    ) -> FdmOutput:
        """Batched MPPI rollout for one current context.

        history: [H, state_dim] or [1, H, state_dim]
        local_map: [C, Hm, Wm] or [1, C, Hm, Wm]
        action_sequences: [Cands, N, 3]
        """
        if history.dim() == 2:
            history = history.unsqueeze(0)
        if local_map.dim() == 3:
            local_map = local_map.unsqueeze(0)
        cands = action_sequences.shape[0]
        h = history.expand(cands, -1, -1).contiguous()
        m = local_map.expand(cands, -1, -1, -1).contiguous()
        return self.forward(h, m, action_sequences)


def build_model(cfg_dict: dict[str, Any]) -> HighLevelFDM:
    return HighLevelFDM(FdmModelConfig.from_dict(cfg_dict))
