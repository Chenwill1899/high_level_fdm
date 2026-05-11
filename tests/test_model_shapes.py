import torch

from hfdm.models.high_level_fdm import FdmModelConfig, HighLevelFDM


def test_model_shapes():
    cfg = FdmModelConfig(state_dim=10, map_channels=3, map_size=32, risk_dim=6)
    model = HighLevelFDM(cfg)
    out = model(
        torch.zeros(4, 10, 10),
        torch.zeros(4, 3, 32, 32),
        torch.zeros(4, 12, 3),
    )
    assert out.pose.shape == (4, 12, 4)
    assert out.risk_logits.shape == (4, 12, 6)
    assert out.applied_twist.shape == (4, 12, 3)
