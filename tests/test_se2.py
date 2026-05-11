import torch

from hfdm.common.se2 import integrate_twist_torch


def test_integrate_forward():
    twist = torch.zeros(2, 10, 3)
    twist[..., 0] = 1.0
    pose = integrate_twist_torch(twist, 0.1)
    assert torch.allclose(pose[:, -1, 0], torch.ones(2), atol=1e-5)
    assert torch.allclose(pose[:, -1, 1], torch.zeros(2), atol=1e-5)
