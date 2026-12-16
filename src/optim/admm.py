from dataclasses import fields
from typing import Callable, Union

import torch

from criterion.collections import DualCriterion
from kernels.kernel import KernelMatvecOperator

from .superadmm_qp import SuperADMMConfig, superadmm_box_qp


KBlk = Union[torch.Tensor, Callable, KernelMatvecOperator]
_GRAM_BYTES_CAP = 1 << 30


def _finite_box(lower, upper):
    margin = torch.finfo(lower.dtype).max / 8
    lower = lower.clone()
    upper = upper.clone()
    lower[~torch.isfinite(lower)] = -margin
    upper[~torch.isfinite(upper)] = margin
    return lower, upper


def _materialize_gram(K_blk, n, dtype, device):
    if isinstance(K_blk, torch.Tensor):
        return K_blk
    if n * n * torch.empty((), dtype=dtype).element_size() > _GRAM_BYTES_CAP:
        return K_blk
    dense_fn = getattr(K_blk, "dense", None)
    if dense_fn is None:
        return K_blk
    return dense_fn()


def solve_unconstrained_cholesky(K, Y, extra_diag):
    if not isinstance(K, torch.Tensor):
        return torch.linalg.solve(K(Y), Y)
    Q = K.clone()
    Q.diagonal().add_(extra_diag[:, 0])
    factor = torch.linalg.cholesky(Q)
    return torch.cholesky_solve(Y, factor)


class SuperADMMOptimizer:
    def __init__(
        self,
        kkt_tol=1e-6,
        admm_max_iter=60,
        eps_abs=1e-8,
        eps_rel=0.0,
        cg_tol=0.25,
        cg_max_iter=10,
        collect_stats=False,
        main_block_size=None,
        verbose=False,
        **kwargs,
    ):
        self.kkt_tol = kkt_tol
        self.collect_stats = collect_stats
        self.main_block_size = main_block_size
        self.admm_config = SuperADMMConfig(
            max_iter=admm_max_iter,
            eps_abs=eps_abs,
            eps_rel=eps_rel,
            cg_tol=cg_tol,
            cg_max_iter=cg_max_iter,
            verbose=verbose,
            keep_history=False,
            collect_stats=collect_stats,
        )
        for key, value in kwargs.items():
            if hasattr(self.admm_config, key):
                setattr(self.admm_config, key, value)
        self.last_call = {}
        self.graph_cache = {}

    def check_optimality(self, alpha, grad, lower, upper, tol=1e-6):
        projected = grad.clone()
        projected[alpha <= lower + tol].clamp_(min=0)
        projected[alpha >= upper - tol].clamp_(max=0)
        return projected.abs().max().item() < tol

    @staticmethod
    def _quadratic_rhs(alpha, grad_f, hessian, K_grad_rest):
        return hessian * alpha - grad_f - K_grad_rest

    @staticmethod
    def _block_objective(criterion, K, K_grad_rest, alpha, y):
        return (
            criterion(alpha, y)
            + (alpha * K_grad_rest).sum(dim=0)
            + 0.5 * (alpha * (K @ alpha)).sum(dim=0)
        )

    def minimize(
        self,
        criterion: DualCriterion,
        K_blk,
        K_grad_rest,
        alpha_init,
        y,
        max_iter=50,
        **kwargs,
    ):
        alpha = alpha_init
        K_blk = _materialize_gram(K_blk, alpha.size(0), alpha.dtype, alpha.device)
        lower, upper = criterion.box(y)
        box_lower, box_upper = lower, upper
        config = self.admm_config
        if "admm_max_iter" in kwargs:
            config = SuperADMMConfig(**{
                **{f.name: getattr(config, f.name) for f in fields(SuperADMMConfig)},
                "max_iter": kwargs["admm_max_iter"],
            })
        n_sqp = 1 if criterion.dual_is_quadratic else max_iter
        last_res = None
        sweeps = 0
        pcg_iters = 0
        for _ in range(n_sqp):
            grad_f = criterion.grad(alpha, y)
            hessian = criterion.hess(alpha, y)
            Y = self._quadratic_rhs(alpha, grad_f, hessian, K_grad_rest)
            if criterion.box_kind == "unconstrained":
                candidate = solve_unconstrained_cholesky(K_blk, Y, hessian)
                last_res = None
            else:
                last_res = superadmm_box_qp(
                    K_blk,
                    Y,
                    box_lower,
                    box_upper,
                    X0=alpha,
                    config=config,
                    extra_diag=hessian,
                    mu_low=criterion.mu_low,
                    graph_cache=self.graph_cache,
                    main_block_size=self.main_block_size,
                )
                sweeps += last_res.n_iter
                pcg_iters += last_res.n_pcg_iters_total
                candidate = getattr(last_res, "Z_best", last_res.Z)
                candidate = torch.clamp(candidate, min=box_lower, max=box_upper)
            finite = torch.isfinite(candidate).all(dim=0)
            if criterion.dual_is_quadratic:
                accept = finite
            else:
                old_f = self._block_objective(criterion, K_blk, K_grad_rest, alpha, y)
                new_f = self._block_objective(criterion, K_blk, K_grad_rest, candidate, y)
                accept = finite & (new_f < old_f) & torch.isfinite(new_f)
            alpha = torch.where(accept.unsqueeze(0), candidate, alpha)
        self.last_call = {"n_sqp": n_sqp, "n_admm_sweeps": sweeps}
        if self.collect_stats and last_res is not None:
            self.last_call.update(
                n_admm_pcg_iters_total=pcg_iters,
                status=last_res.status,
                r_prim=float(last_res.r_prim.max().item()),
                r_dual=float(last_res.r_dual.max().item()),
                R_min=float(last_res.R.min().item()),
                R_max=float(last_res.R.max().item()),
                bound_min=float(last_res.bound.min().item()),
                bound_max=float(last_res.bound.max().item()),
            )
        return alpha
