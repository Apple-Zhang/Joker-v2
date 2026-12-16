import pytest
import torch

from criterion.collections import Huber, SquaredHinge
from optim.admm import SuperADMMOptimizer
from optim.superadmm_qp import (
    GraphedDWADMM,
    SuperADMMConfig,
    compute_eps_cert,
    pcg_single,
    superadmm_box_qp,
)


def _qp(n=32, m=1, dtype=torch.float32, device="cpu"):
    torch.manual_seed(20)
    x = torch.randn(n, 4, device=device, dtype=dtype)
    K = torch.exp(-0.3 * torch.cdist(x, x).square())
    Y = torch.randn(n, m, device=device, dtype=dtype)
    lower = torch.full_like(Y, -0.7)
    upper = torch.full_like(Y, 0.7)
    X0 = torch.zeros_like(Y)
    hessian = torch.full_like(Y, 0.125)
    return K, Y, lower, upper, X0, hessian


def test_pcg_loop_end_respects_check_every():
    A = torch.eye(4, dtype=torch.float64)
    b = torch.ones(4, 1, dtype=torch.float64)
    _, iterations = pcg_single(
        lambda x: A @ x, b, torch.ones(4, 1, dtype=torch.float64),
        tol=0, atol=0.5, max_iter=3, check_every=2,
    )
    assert iterations.item() == 2


def test_certificate_matches_explicit_formula():
    K, Y, lower, upper, X0, hessian = _qp(dtype=torch.float64)
    Z = X0 + 0.1
    Ydual = torch.randn_like(Y)
    f0 = 0.5 * (X0 * (K @ X0 + hessian * X0)).sum(0) - (Y * X0).sum(0)
    eps, fZ = compute_eps_cert(K, Y, Z, Ydual, lower, upper, f0, 0.125, hessian)
    QZ = K @ Z + hessian * Z
    expected_f = 0.5 * (Z * QZ).sum(0) - (Y * Z).sum(0)
    D = f0 - expected_f
    nu = torch.where(
        ((Z >= upper) & (Ydual > 0)) | ((Z <= lower) & (Ydual < 0)),
        Ydual, torch.zeros_like(Ydual),
    )
    r2 = ((QZ - Y + nu) ** 2).sum(0)
    expected_eps = torch.where(
        D > 0, torch.clamp(2 * r2 / (0.125 * D.clamp_min(1e-30)), max=1),
        torch.where(r2 == 0, torch.zeros_like(D), torch.ones_like(D)),
    )
    torch.testing.assert_close(fZ, expected_f)
    torch.testing.assert_close(eps, expected_eps)


def test_eager_best_is_feasible_and_matches_projected_gradient_reference():
    K, Y, lower, upper, X0, hessian = _qp(n=24, dtype=torch.float64)
    cfg = SuperADMMConfig(
        stop_mode="eps_cert", eps_target=1e-8, max_iter=160,
        cg_steps=30, window=4, use_graph=False,
    )
    result = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian, mu_low=0.125
    )
    Q = K + 0.125 * torch.eye(24, dtype=torch.float64)
    reference = X0.clone()
    step = 1 / torch.linalg.eigvalsh(Q).max()
    for _ in range(5000):
        reference = torch.clamp(reference - step * (Q @ reference - Y), min=lower, max=upper)
    ref_f = 0.5 * (reference * (Q @ reference)).sum(0) - (Y * reference).sum(0)
    violation = torch.maximum(lower - result.Z_best, result.Z_best - upper).clamp_min(0).max()
    assert violation.item() == 0.0
    assert torch.isfinite(result.Z_best).all()
    assert result.best_f.max().item() <= ref_f.max().item() + 2e-5


@pytest.mark.parametrize("criterion", [Huber(2.0), SquaredHinge(2.0)])
def test_outer_returns_strictly_feasible_huber_and_l2svc(criterion):
    K, Y, lower, upper, X0, hessian = _qp(n=24)
    labels = torch.sign(torch.randn(24, 1))
    rest = torch.randn_like(Y)
    optimizer = SuperADMMOptimizer(admm_max_iter=40, cg_steps=15, use_graph=False)
    alpha = optimizer.minimize(criterion, K, rest, X0, labels)
    lo, hi = criterion.box(labels)
    violation = torch.maximum(lo - alpha, alpha - hi).clamp_min(0).max()
    assert violation.item() == 0.0
    assert torch.isfinite(alpha).all()


def test_tail_routes_to_cholesky_and_matches_eager():
    K, Y, lower, upper, X0, hessian = _qp(n=16)
    cfg = SuperADMMConfig(max_iter=20, cg_steps=12, use_graph=False)
    eager = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian, mu_low=0.125
    )
    tail = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian,
        mu_low=0.125, graph_cache={}, main_block_size=32,
    )
    torch.testing.assert_close(tail.Z_best, eager.Z_best, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(tail.best_f, eager.best_f, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 10])
def test_graph_matches_eager(m):
    K, Y, lower, upper, X0, hessian = _qp(n=64, m=m, device="cuda")
    cfg = SuperADMMConfig(max_iter=20, cg_steps=8, window=4, use_graph=False)
    eager = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian, mu_low=0.125
    )
    cache = {}
    graphed = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=SuperADMMConfig(max_iter=20, cg_steps=8),
        extra_diag=hessian, mu_low=0.125, graph_cache=cache, main_block_size=64,
    )
    assert len(cache) == 1
    assert graphed.n_iter == eager.n_iter
    torch.testing.assert_close(graphed.Z_best, eager.Z_best, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(graphed.best_f, eager.best_f, rtol=2e-5, atol=2e-5)
    violation = torch.maximum(lower - graphed.Z_best, graphed.Z_best - upper).clamp_min(0).max()
    assert violation.item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_1000_replays_memory_stable():
    K, Y, lower, upper, X0, hessian = _qp(n=32, device="cuda")
    graph = GraphedDWADMM(32, 1, window=4, cg_steps=4, device="cuda", compile_pcg=True)
    for _ in range(10):
        graph.solve(Q=K, Y=Y, lower=lower, upper=upper, X0=X0, mu_low=0.125,
                    max_iter=4, extra_diag=hessian)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    for _ in range(1000):
        graph.solve(Q=K, Y=Y, lower=lower, upper=upper, X0=X0, mu_low=0.125,
                    max_iter=4, extra_diag=hessian)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    assert after[0] <= before[0] + 1024
    assert after[1] <= before[1] + 1024 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_clustered_alpha_growth_stays_finite():
    K, Y, lower, upper, X0, hessian = _qp(n=64, device="cuda")
    K.copy_(torch.eye(64, device="cuda") + 0.999 * torch.ones(64, 64, device="cuda"))
    cfg = SuperADMMConfig(max_iter=60, cg_steps=10, alpha=8.0)
    result = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian,
        mu_low=0.125, graph_cache={}, main_block_size=64,
    )
    assert torch.isfinite(result.Z_best).all()
    assert result.R.max().item() <= 1e4
    assert result.R.min().item() >= 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compiled_pcg_graph_matches_eager():
    K, Y, lower, upper, X0, hessian = _qp(n=32, device="cuda")
    cfg = SuperADMMConfig(max_iter=8, cg_steps=4, use_graph=False)
    eager = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian, mu_low=0.125
    )
    cfg = SuperADMMConfig(max_iter=8, cg_steps=4, compile_pcg=True)
    compiled = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian,
        mu_low=0.125, graph_cache={}, main_block_size=32,
    )
    torch.testing.assert_close(compiled.Z_best, eager.Z_best, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(compiled.best_f, eager.best_f, rtol=3e-5, atol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_non_multiple_window_does_not_overshoot_graph_iterations():
    K, Y, lower, upper, X0, hessian = _qp(n=32, device="cuda")
    cache = {}
    cfg = SuperADMMConfig(max_iter=5, cg_steps=4, compile_pcg=False)
    result = superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=cfg, extra_diag=hessian,
        mu_low=0.125, graph_cache=cache, main_block_size=32,
    )
    assert result.n_iter <= 5
    assert not cache
