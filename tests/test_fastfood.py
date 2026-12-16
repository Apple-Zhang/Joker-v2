import numpy as np
import torch
from scipy.linalg import hadamard

from kernels.fastfood import Fastfood, _fwht_torch


def test_torch_fwht_matches_scipy():
    torch.manual_seed(0)
    x = torch.randn(3, 8, dtype=torch.float64)
    expected = torch.from_numpy(x.numpy() @ hadamard(8))
    torch.testing.assert_close(_fwht_torch(x), expected)


def test_fastfood_shape_and_determinism():
    torch.manual_seed(4)
    np.random.seed(4)
    feature = Fastfood(4, 2, sigma=1.3, device="cpu", dtype=torch.float32)
    x = torch.randn(5, 4)
    first = feature.apply_feature_map(x)
    second = feature.apply_feature_map(x)
    assert first.shape == (5, 8)
    torch.testing.assert_close(first, second)
    assert torch.isfinite(first).all()
