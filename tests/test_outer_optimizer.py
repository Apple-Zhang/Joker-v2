from types import SimpleNamespace

import pytest
import torch

import optim.admm as admm_module
from criterion.collections import EpsInsensitive, Huber, LogLoss, MeanSquareError, SquaredHinge
from joker import InexactJoker, Joker
from kernels.kernel import KeRBF, KernelBase
from optim.admm import SuperADMMOptimizer, solve_unconstrained_cholesky


def test_rhs_eliminates_duplicate_block_matvec():
    torch.manual_seed(0)
    n = 12
    K = torch.randn(n, n, dtype=torch.float64)
    K = K @ K.T + torch.eye(n, dtype=torch.float64)
    alpha = torch.randn(n, 1, dtype=torch.float64)
    y = torch.randn(n, 1, dtype=torch.float64)
    rest = torch.randn(n, 1, dtype=torch.float64)
    criterion = MeanSquareError(2.0)
    grad_f = criterion.grad(alpha, y)
    hessian = criterion.hess(alpha, y)
    actual = SuperADMMOptimizer._quadratic_rhs(alpha, grad_f, hessian, rest)
    full_grad = grad_f + rest + K @ alpha
    expected = (K @ alpha + hessian * alpha) - full_grad
    torch.testing.assert_close(actual, expected)


def test_dense_gram_and_hessian_reach_solver(monkeypatch):
    torch.manual_seed(1)
    n = 8
    K = torch.exp(-torch.cdist(torch.randn(n, 3), torch.randn(n, 3)).square())
    K = (K + K.T) / 2
    captured = {}

    def fake_solver(K_arg, Y, lower, upper, X0, config, extra_diag, **kwargs):
        captured["K"] = K_arg
        captured["diag"] = torch.diagonal(K_arg) + extra_diag[:, 0]
        return SimpleNamespace(
            Z_best=X0.clone(), Z=X0.clone(), n_iter=0, n_pcg_iters_total=0,
            status=[], r_prim=torch.zeros(1), r_dual=torch.zeros(1),
            R=torch.ones_like(X0), bound=torch.ones(1),
        )

    monkeypatch.setattr(admm_module, "superadmm_box_qp", fake_solver)
    optimizer = SuperADMMOptimizer(collect_stats=False)
    alpha = torch.zeros(n, 1)
    y = torch.randn(n, 1)
    result = optimizer.minimize(Huber(2.0), K, torch.randn(n, 1), alpha, y)
    assert isinstance(captured["K"], torch.Tensor)
    torch.testing.assert_close(captured["diag"], torch.diagonal(K) + 0.5)
    assert (result <= 1).all()
    assert "r_prim" not in optimizer.last_call


def test_unconstrained_krr_matches_dense_cholesky():
    torch.manual_seed(2)
    n = 24
    x = torch.randn(n, 4, dtype=torch.float64)
    kernel = KeRBF(0.3)
    K = kernel(x, x)
    criterion = MeanSquareError(2.0)
    alpha = torch.randn(n, 1, dtype=torch.float64)
    y = torch.randn(n, 1, dtype=torch.float64)
    rest = torch.randn(n, 1, dtype=torch.float64)
    hessian = criterion.hess(alpha, y)
    Y = SuperADMMOptimizer._quadratic_rhs(alpha, criterion.grad(alpha, y), hessian, rest)
    actual = SuperADMMOptimizer().minimize(criterion, K, rest, alpha, y)
    expected = torch.linalg.solve(K + 0.5 * torch.eye(n, dtype=torch.float64), Y)
    torch.testing.assert_close(actual, expected)
    direct = solve_unconstrained_cholesky(K, Y, hessian)
    torch.testing.assert_close(direct, expected)


def test_exact_model_state_update_and_log_initialization():
    KernelBase._use_keops = False
    torch.manual_seed(3)
    x = torch.randn(32, 4, dtype=torch.float64)
    y = torch.randn(32, 1, dtype=torch.float64)
    model = Joker(
        x, y, torch.float64, KeRBF(0.2), MeanSquareError(1.0),
        opt_blksz=8, data_blksz=8, device="cpu", physical_shuffle=False,
        kernel_backend="dense", quiet=True,
    )
    model.fit(2, verbose_freq=0)
    expected_beta = model.kernel(model.x, model.x) @ model.alpha
    torch.testing.assert_close(model.beta, expected_beta, rtol=1e-9, atol=1e-9)

    labels = torch.sign(torch.randn(32, 1, dtype=torch.float64))
    criterion = LogLoss(1.0, dtype=torch.float64)
    log_model = Joker(
        x, labels, torch.float64, KeRBF(0.2), criterion,
        opt_blksz=8, data_blksz=8, device="cpu", physical_shuffle=False,
        kernel_backend="dense", quiet=True,
    )
    expected = log_model.kernel(log_model.x, log_model.x) @ log_model.alpha
    torch.testing.assert_close(log_model.beta, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("feature_type", ["rff", "fastfood"])
def test_inexact_model_smoke(feature_type):
    torch.manual_seed(4)
    x = torch.randn(16, 4)
    y = torch.randn(16, 1)
    model = InexactJoker(
        x, y, torch.float32, KeRBF(0.2), MeanSquareError(1.0), n_features=8,
        opt_blksz=8, data_blksz=8, device="cpu", feature_type=feature_type,
        kernel_backend="dense", quiet=True,
    )
    model.fit(1, verbose_freq=0)
    prediction = model.predict(x)
    assert prediction.shape == (16, 1)
    assert torch.isfinite(prediction).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flash_krr_outer_step():
    torch.manual_seed(5)
    x = torch.randn(256, 90, device="cuda")
    y = torch.randn(256, 1, device="cuda")
    model = Joker(
        x, y, torch.float32, KeRBF(0.01), MeanSquareError(1.0),
        opt_blksz=64, data_blksz=64, device="cuda", kernel_backend="flash",
        quiet=True, seed=7,
    )
    model.fit(2, verbose_freq=0)
    assert torch.isfinite(model.alpha).all()
    assert torch.isfinite(model.beta).all()
    prediction = model.predict(x[:16])
    assert prediction.shape == (16, 1)
    assert torch.isfinite(prediction).all()
    model.fit(1, val_x=x[:16], val_y=y[:16], verbose_freq=1)
    assert "train_time" in model.fit_history[0]


def test_svr_without_curvature_uses_kkt_eager():
    torch.manual_seed(31)
    x = torch.randn(12, 3, dtype=torch.float64)
    K = KeRBF(0.4)(x, x)
    y = torch.randn(12, 1, dtype=torch.float64)
    alpha = torch.zeros_like(y)
    optimizer = SuperADMMOptimizer(admm_max_iter=3, cg_max_iter=15, use_graph=False)
    result = optimizer.minimize(
        EpsInsensitive(1.0, 0.1), K, torch.randn_like(y), alpha, y, max_iter=1
    )
    assert torch.isfinite(result).all()
    assert (result.abs() <= 1).all()


def _make_legacy_fit_model(x, y):
    return Joker(
        x, y, torch.float64, KeRBF(0.2), Huber(1.0),
        opt_blksz=8, data_blksz=8, device="cpu", physical_shuffle=False,
        kernel_backend="dense", admm_max_iter=4, cg_max_iter=8,
        use_graph=False, compile_pcg=False, quiet=True,
    )


def test_legacy_fit_arguments_match_clean_call():
    torch.manual_seed(41)
    x = torch.randn(24, 3, dtype=torch.float64)
    y = torch.randn(24, 1, dtype=torch.float64)
    clean = _make_legacy_fit_model(x, y)
    legacy_positional = _make_legacy_fit_model(x, y)
    legacy_keyword = _make_legacy_fit_model(x, y)

    clean.fit(3, max_iter_subprob=2, blk_strategy="cyclic", verbose_freq=0)
    legacy_positional.fit(3, 2, 16.0, 1000, 0.5, "cyclic", verbose_freq=0)
    legacy_keyword.fit(
        3, max_iter_subprob=2, max_region_size=32.0,
        region_shrink_freq=500, region_shrink_rate=0.25,
        blk_strategy="cyclic", verbose_freq=0,
    )

    for model in (legacy_positional, legacy_keyword):
        torch.testing.assert_close(model.alpha, clean.alpha, rtol=0, atol=0)
        torch.testing.assert_close(model.beta, clean.beta, rtol=0, atol=0)
        torch.testing.assert_close(model.predict(x), clean.predict(x), rtol=0, atol=0)


def test_fit_does_not_forward_trust_region_arguments(monkeypatch):
    torch.manual_seed(42)
    x = torch.randn(16, 3, dtype=torch.float64)
    y = torch.randn(16, 1, dtype=torch.float64)
    model = _make_legacy_fit_model(x, y)
    captured = {}
    minimize = model.optim.minimize

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return minimize(*args, **kwargs)

    monkeypatch.setattr(model.optim, "minimize", spy)
    model.fit(
        1, max_iter_subprob=2, max_region_size=16.0,
        region_shrink_freq=1000, region_shrink_rate=0.5,
        blk_strategy="cyclic", verbose_freq=0,
    )
    assert captured["max_iter"] == 2
    assert "max_region_size" not in captured
