from __future__ import annotations

import json

import torch

from hfdm.models.high_level_fdm import FdmModelConfig, HighLevelFDM


def test_single_channel_h25_model_forward_shapes():
    cfg = FdmModelConfig(map_channels=1, map_size=64, risk_dim=6)
    model = HighLevelFDM(cfg)

    out = model(
        torch.zeros(2, 10, 10),
        torch.zeros(2, 1, 64, 64),
        torch.zeros(2, 25, 3),
    )

    assert out.pose.shape == (2, 25, 4)
    assert out.risk_logits.shape == (2, 25, 6)
    assert out.applied_twist.shape == (2, 25, 3)


def test_export_writes_h25_torchscript_and_metadata(tmp_path):
    from hfdm.cli.export_model import export_to_torchscript

    model_cfg = {
        "state_dim": 10,
        "action_dim": 3,
        "pose_dim": 4,
        "risk_dim": 6,
        "map_channels": 1,
        "map_size": 64,
        "map_resolution": 0.1,
        "dt": 0.1,
        "hidden_dim": 16,
        "history_gru_layers": 1,
        "decoder_gru_layers": 1,
        "action_embed_dim": 8,
        "map_embed_dim": 16,
        "path_sample_radius_cells": [0],
        "dropout": 0.0,
    }
    model = HighLevelFDM(FdmModelConfig.from_dict(model_cfg))
    checkpoint = tmp_path / "best.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_cfg": model_cfg}, checkpoint)

    out_path = export_to_torchscript(
        config={
            "data": {
                "history_len": 10,
                "horizon": 25,
                "dt": 0.1,
                "risk_names": [
                    "collision",
                    "high_cost",
                    "stuck",
                    "tracking_failure",
                    "untraversable",
                    "any",
                ],
            },
            "model": model_cfg,
        },
        checkpoint_path=checkpoint,
        out_path=tmp_path / "export" / "fdm_ts.pt",
    )

    loaded = torch.jit.load(str(out_path), map_location="cpu")
    pose, risk, applied = loaded(
        torch.zeros(1, 10, 10),
        torch.zeros(1, 1, 64, 64),
        torch.zeros(1, 25, 3),
    )

    metadata = json.loads((out_path.parent / "fdm_metadata.json").read_text(encoding="utf-8"))
    assert pose.shape == (1, 25, 4)
    assert risk.shape == (1, 25, 6)
    assert applied.shape == (1, 25, 3)
    assert metadata["horizon"] == 25
    assert metadata["history_len"] == 10
    assert metadata["map_size"] == 64
    assert metadata["map_channels"] == 1
    assert metadata["dt"] == 0.1
    assert metadata["map_max_cost"] == 100.0
    assert metadata["risk_names"][-1] == "any"
