import math

import pytest
import torch

from kernels.kernel import KeLaplace, KeRBF
from kernels.rff import ChunkedRFFBackend


def _relative(actual, expected):
    return (
        torch.linalg.vector_norm(actual.double() - expected)
        / torch.linalg.vector_norm(expected).clamp_min(1e-300)
    ).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "kernel_name,precision",
    [("rbf", "auto"), ("rbf", "fp32"), ("lap", "fp32"), ("lap", "tf32")],
)
def test_chunked_rff_against_fp64_golden(kernel_name, precision):
    torch.manual_seed(123)
    x = torch.randn(32, 11, device="cuda")
    theta = torch.randn(2048, 3, device="cuda")
    delta = 0.1 * torch.randn(32, 3, device="cuda")
    kernel = KeRBF(0.17) if kernel_name == "rbf" else KeLaplace(0.17)
    backend = ChunkedRFFBackend(
        kernel,
        dim=x.size(1),
        n_features=theta.size(0),
        block_size=x.size(0),
        workspace_rows=x.size(0),
        n_target=theta.size(1),
        device="cuda",
        m_chunk=256,
        projection_precision=precision,
    )
    psi = (
        torch.cos(x.double() @ backend.weight.double().T + backend.bias.double())
        * math.sqrt(2.0 / theta.size(0))
    )
    expected_gram = psi @ psi.T
    expected_cross = psi @ theta.double()
    gram, cross = backend.forward_train(x, theta)
    assert _relative(gram, expected_gram) < 1e-3
    assert _relative(cross, expected_cross) < 1e-3
    assert torch.isfinite(gram).all()
    assert torch.isfinite(cross).all()

    actual_theta = theta.clone()
    backend.update_theta(actual_theta, delta, x=x)
    expected_theta = theta.double() + psi.T @ delta.double()
    assert _relative(actual_theta, expected_theta) < 1e-3
    assert torch.isfinite(actual_theta).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rff_cache_cap_recomputes_update():
    torch.manual_seed(321)
    x = torch.randn(24, 7, device="cuda")
    theta = torch.randn(512, 2, device="cuda")
    delta = 0.1 * torch.randn(24, 2, device="cuda")
    backend = ChunkedRFFBackend(
        KeLaplace(0.2),
        dim=7,
        n_features=512,
        block_size=24,
        workspace_rows=24,
        n_target=2,
        m_chunk=128,
        cache_cap_bytes=0,
        projection_precision="fp32",
    )
    assert not backend.cache_enabled
    assert backend.psi_cache is None
    psi = (
        torch.cos(x.double() @ backend.weight.double().T + backend.bias.double())
        * math.sqrt(2.0 / theta.size(0))
    )
    gram, cross = backend.forward_train(x, theta)
    assert _relative(gram, psi @ psi.T) < 1e-3
    assert _relative(cross, psi @ theta.double()) < 1e-3
    actual_theta = theta.clone()
    backend.update_theta(actual_theta, delta, x=x)
    assert _relative(actual_theta, theta.double() + psi.T @ delta.double()) < 1e-3
