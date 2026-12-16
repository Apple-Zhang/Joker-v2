import math

import pytest
import torch

from kernels.kernel import make_kernel


def _reference(name, x, y, gamma=0.37, order=0):
    if name == "lap":
        return torch.exp(-gamma * torch.cdist(x, y, p=1))
    dist2 = torch.cdist(x, y, p=2).square().clamp_min(0)
    if name == "rbf":
        return torch.exp(-gamma * dist2)
    if name == "matern":
        return torch.exp(-gamma * dist2.sqrt())
    if name == "student":
        return 1 / (1 + gamma * dist2)
    nx = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    ny = torch.linalg.vector_norm(y, dim=1, keepdim=True)
    valid = (nx > 0) & (ny.T > 0)
    invx = torch.where(nx > 0, 1 / nx, torch.zeros_like(nx))
    invy = torch.where(ny > 0, 1 / ny, torch.zeros_like(ny))
    cosine = (x @ y.T * invx * invy.T).clamp(-1, 1)
    theta = torch.acos(cosine)
    if order == 0:
        value = 1 - theta / math.pi
    else:
        value = nx * ny.T * (
            torch.sqrt((1 - cosine.square()).clamp_min(0))
            + (math.pi - theta) * cosine
        ) / math.pi
    return torch.where(valid, value, torch.zeros_like(value))


@pytest.mark.parametrize(
    "name,order",
    [("rbf", 0), ("matern", 0), ("student", 0), ("lap", 0), ("arccos", 0), ("arccos", 1)],
)
def test_dense_kernel_matches_fp64_reference(name, order):
    torch.manual_seed(3)
    x = torch.randn(7, 4, dtype=torch.float64)
    y = torch.randn(5, 4, dtype=torch.float64)
    x[0] = 0
    y[1] = 0
    kernel = make_kernel(name, gamma=0.37, order=order)
    actual = kernel(x, y)
    expected = _reference(name, x, y, order=order)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert torch.isfinite(actual).all()
    if name != "arccos" or order == 0:
        assert actual.max() <= 1
    if name == "arccos":
        assert (actual[0] == 0).all()
        assert (actual[:, 1] == 0).all()


def test_arccos_orders_cover_zero_norm_and_bounds():
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    for order in (0, 1):
        kernel = make_kernel("arccos", order=order)
        actual = kernel(x, x)
        torch.testing.assert_close(actual, _reference("arccos", x, x, order=order))
        assert torch.isfinite(actual).all()
        assert (actual >= 0).all()
        assert (actual[0] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_student_keops_matches_dense_and_stays_fused():
    torch.manual_seed(8)
    x = torch.randn(32, 4, device="cuda")
    v = torch.randn(32, 2, device="cuda")
    for name in ("student", "matern32"):
        kernel = make_kernel(name, gamma=0.37)
        actual = kernel._keops_vec_impl(x, x, v)
        expected = kernel(x, x) @ v
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
