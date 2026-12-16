"""Batched SuperADMM solver for box-constrained QP.

Problem
-------
    min_X  F(X) = 1/2 tr(X^T K X) - tr(Y^T X)
    s.t.   l <= X_ij <= u       (elementwise box)

This is the A = I special case of the QP solved by superADMM
(Verheijen, Goswami, Lazar, arXiv:2506.11608, "superADMM: Solving Quadratic
Programs Faster with Dynamic Weighting ADMM"):

    min_x 1/2 x^T P x + q^T x   s.t.  l <= A x <= u
    with P = K, q = -Y, A = I.

Because A = I, the (n+m) (n+m) linear system of the paper collapses to an
n x n system (indirect method) which we solve with batched (preconditioned)
CG:

    (K + sigma I + R^k) x^{k+1} = sigma x^k + R^k z^k - y^k + Y,     (1)

where R^k = diag(rho_i^k) is the per-coordinate penalty matrix, z is the
projected copy of x and y is the (unscaled) dual variable.  Then

    z^{k+1} = clip(x^{k+1} + y^k / R^k, l, u)                       (2)
    y^{k+1} = y^k + R^k (x^{k+1} - z^{k+1})                          (3)

and the dynamic weighting (the source of superlinear convergence)

    rho_i^{k+1} = min(b,  alpha rho_i^k)      if z_i^{k+1} in {l_i, u_i}
                  max(1/b, rho_i^k / alpha)   otherwise              (4)

with alpha > 1.  The numerical bound b is reduced by tau in (0,1) whenever
the linear-solve residual epsilon is not clearly below the primal/dual
residuals; if b < 1 the column can no longer reach the requested accuracy.

Termination (per column) uses the same residuals as the paper:

    r_prim = ||x - z||_inf,      r_dual = ||K x - Y + y||_inf,
    r_prim <= eps_abs + eps_rel * max(||x||_inf, ||z||_inf),
    r_dual <= eps_abs + eps_rel * max(||q||_inf, ||Kx||_inf, ||y||_inf).

All computations are batched over the m columns; K is applied with one GEMM
per CG iteration, R/z/y updates are elementwise, and the whole outer loop has
no per-column Python branch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

KLike = Union[Tensor, Callable[[Tensor], Tensor]]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _apply(K: KLike, V: Tensor) -> Tensor:
    if callable(K):
        return K(V)
    return K @ V


def projected_gradient(X: Tensor, G: Tensor, l: Tensor, u: Tensor) -> Tensor:
    return X - torch.clamp(X - G, min=l, max=u)


def qp_objective(X: Tensor, Y: Tensor, K: KLike) -> Tensor:
    KX = _apply(K, X)
    return _qp_objective_from_kx(X, Y, KX)


def _qp_objective_from_kx(X: Tensor, Y: Tensor, KX: Tensor) -> Tensor:
    return 0.5 * (X * KX).sum(dim=0) - (Y * X).sum(dim=0)


def eisenstat_walker_eta(r0_norm: Tensor, eta_max: float = 0.25) -> Tensor:
    """Forcing parameter η = min(η_max, sqrt(||r0||_2)).

    sklearn ``newton_cg`` uses η_max = 0.5 (Eisenstat–Walker 1996, Choice 1
    simplified).  SuperADMM uses η_max = 0.25.
    """
    return torch.minimum(r0_norm.new_tensor(float(eta_max)),
                         torch.sqrt(r0_norm.clamp_min(0.0)))


def _pcg_atol(atol, m: int, dtype, device) -> Tensor:
    if isinstance(atol, Tensor):
        t = atol.to(device=device, dtype=dtype).reshape(-1)
        if t.numel() == 1:
            t = t.expand(m)
        return t
    return torch.full((m,), float(atol), dtype=dtype, device=device)


def _pcg_crit(r0_norm: Tensor, eta_max: float, atol) -> Tensor:
    """Stop when ||r||_2 <= max(atol, η ||r0||_2), η = min(η_max, sqrt(||r0||))."""
    atol_t = _pcg_atol(atol, r0_norm.numel(), r0_norm.dtype, r0_norm.device)
    eta = eisenstat_walker_eta(r0_norm.reshape(-1), eta_max)
    return torch.maximum(atol_t, eta * r0_norm.reshape(-1)).reshape_as(r0_norm)


def pcg_single(
    matvec: Callable[[Tensor], Tensor],
    b: Tensor,
    diag: Tensor,
    x0: Optional[Tensor] = None,
    tol: float = 0.0,
    atol=0.0,
    max_iter: int = 200,
    active: Optional[Tensor] = None,
    check_every: int = 1,
) -> Tuple[Tensor, Tensor]:
    """Jacobi-PCG for a single RHS with Eisenstat–Walker truncation.

    ``b`` is ``(n, 1)``.  Stops when ``||r||_2 <= max(atol, η ||r0||_2)`` with
    ``η = min(tol, sqrt(||r0||_2))``.  ``check_every=0`` disables the residual
    check (run ``max_iter`` steps).
    """
    tiny = torch.finfo(b.dtype).tiny
    if active is not None and not bool(active.reshape(-1)[0]):
        p = torch.zeros_like(b) if x0 is None else x0.clone()
        return p, torch.zeros(1, dtype=torch.long, device=b.device)
    p = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(p) if x0 is not None else b.clone()
    rr = (r * r).sum()
    r0norm = torch.sqrt(rr).detach()
    crit = _pcg_crit(r0norm, tol, atol)
    z = r / diag
    d = z.clone()
    rz = (r * z).sum()
    n_iter = 0
    for it in range(max_iter):
        if check_every > 0 and it % check_every == 0 and not bool(torch.sqrt(rr) > crit):
            break
        Bd = matvec(d)
        alpha = rz / (d * Bd).sum().clamp_min(tiny)
        p.addcmul_(d, alpha)
        r.addcmul_(Bd, -alpha)
        z = r / diag
        rz_new = (r * z).sum()
        beta = rz_new / rz.clamp_min(tiny)
        d = torch.addcmul(z, d, beta)
        rz = rz_new
        rr = (r * r).sum()
        n_iter = it + 1
        if check_every > 0 and not bool(torch.sqrt(rr) > crit):
            break
    iters = torch.full((1,), n_iter, dtype=torch.long, device=b.device)
    return p, iters


def pcg_batch(
    matvec: Callable[[Tensor], Tensor],
    b: Tensor,
    diag: Tensor,
    x0: Optional[Tensor] = None,
    tol: float = 0.0,
    atol=0.0,
    max_iter: int = 200,
    active: Optional[Tensor] = None,
    check_every: int = 1,
) -> Tuple[Tensor, Tensor]:
    """Batched Jacobi-preconditioned CG for M x = b (m > 1).

    ``diag`` is the diagonal of the (already shifted) system and serves as the
    Jacobi preconditioner; ``matvec`` applies the full operator.  Stopping is
    per column with Eisenstat–Walker: ``||r||_2 <= max(atol, η ||r0||_2)``,
    ``η = min(tol, sqrt(||r0||_2))``.  The convergence check synchronizes
    only every ``check_every`` iterations (0 = never).
    """
    n, m = b.shape
    tiny = torch.finfo(b.dtype).tiny
    p = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(p) if x0 is not None else b.clone()
    z = r / diag
    d = z.clone()
    rr = (r * r).sum(dim=0)
    rz = (r * z).sum(dim=0)
    r0norm = torch.sqrt(rr).detach()
    crit = _pcg_crit(r0norm, tol, atol)
    if active is None:
        active = torch.ones(m, dtype=torch.bool, device=b.device)
    done = ~active
    iters = torch.zeros(m, dtype=torch.long, device=b.device)
    for it in range(max_iter):
        run = (~done) & (torch.sqrt(rr) > crit)
        if check_every > 0 and it % check_every == 0 and not bool(run.any()):
            break
        Bd = matvec(d)
        dBd = (d * Bd).sum(dim=0)
        alpha = torch.where(run, rz / dBd.clamp_min(tiny), torch.zeros_like(rz))
        p.addcmul_(d, alpha.unsqueeze(0))
        r.addcmul_(Bd, -alpha.unsqueeze(0))
        z = r / diag
        rz_new = (r * z).sum(dim=0)
        beta = torch.where(run, rz_new / rz.clamp_min(tiny), torch.zeros_like(rz))
        d = torch.addcmul(z, beta.unsqueeze(0), d)
        rr_new = (r * r).sum(dim=0)
        rr = torch.where(run, rr_new, rr)
        rz = torch.where(run, rz_new, rz)
        iters = iters + run.long()
        done = done | (torch.sqrt(rr) <= crit)
    return p, iters


def pcg(
    matvec: Callable[[Tensor], Tensor],
    b: Tensor,
    diag: Tensor,
    x0: Optional[Tensor] = None,
    tol: float = 0.0,
    atol=0.0,
    max_iter: int = 200,
    active: Optional[Tensor] = None,
    check_every: int = 1,
) -> Tuple[Tensor, Tensor]:
    """Jacobi-PCG for M x = b.  T=1 uses a scalar loop; both paths truncate."""
    if b.shape[1] == 1:
        return pcg_single(
            matvec, b, diag, x0=x0, tol=tol, atol=atol, max_iter=max_iter,
            active=active, check_every=check_every,
        )
    return pcg_batch(
        matvec, b, diag, x0=x0, tol=tol, atol=atol, max_iter=max_iter,
        active=active, check_every=check_every,
    )


# --------------------------------------------------------------------------- #
# configuration / result
# --------------------------------------------------------------------------- #
@dataclass
class SuperADMMConfig:
    alpha: float = 8.0            # penalty growth factor (matches --alpha default)
    sigma: float = 1e-6           # proximal / regularisation
    rho0: float = 1.0             # initial penalty
    rbound: float = 1e8           # upper bound on the penalty
    guard: str = "stagnation"     # numerical bound criterion:
                                  # "stagnation": shrink b when r_dual stops
                                  #   improving (robust with inexact solves),
                                  # "paper": eps vs residuals (C code; assumes
                                  #   an essentially exact linear solve),
                                  # "amplified": R*eps vs residuals,
                                  # "none": never shrink
    stagnation_patience: int = 4  # iterations without 10% r_dual improvement
    stagnation_factor: float = 0.9
    tau: float = 0.5              # bound reduction factor
    eps_abs: float = 1e-8
    eps_rel: float = 0.0
    max_iter: int = 500
    cg_tol: float = 0.25          # Eisenstat–Walker η_max (sklearn newton_cg uses 0.5)
    cg_atol: float = 0.0          # absolute 2-norm tolerance (0 -> 0.1 * eps_abs)
    cg_max_iter: int = 200
    cg_check_every: int = 1
    warm_start: bool = True       # start PCG from the previous x
    bound_eps: float = 0.0
    keep_history: bool = True
    verbose: bool = False


@dataclass
class SuperADMMResult:
    X: Tensor
    Z: Tensor
    Ydual: Tensor
    R: Tensor
    bound: Tensor
    F: Tensor
    r_prim: Tensor
    r_dual: Tensor
    converged: Tensor
    n_iter: int
    n_pcg_iters_total: int = 0
    status: List[str] = field(default_factory=list)
    history: Dict[str, Tensor] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# solver
# --------------------------------------------------------------------------- #
def superadmm_box_qp(
    K: KLike,
    Y: Tensor,
    l,
    u,
    X0: Optional[Tensor] = None,
    config: Optional[SuperADMMConfig] = None,
    callback: Optional[Callable[[int, dict], None]] = None,
    extra_diag: Optional[Tensor] = None,
) -> SuperADMMResult:
    """Batched superADMM for  min 1/2 tr(X'KX) - tr(Y'X),  X in [l,u]."""
    cfg = config or SuperADMMConfig()
    if not isinstance(Y, Tensor):
        Y = torch.as_tensor(Y)
    if Y.dim() != 2:
        raise ValueError("Y must be (n, m)")
    n, m = Y.shape
    dtype, device = Y.dtype, Y.device

    K_t = None if callable(K) else torch.as_tensor(K, dtype=dtype, device=device)
    K_apply: KLike = (lambda v: K(v)) if callable(K) else K_t

    def _bound(v):
        t = torch.as_tensor(v, dtype=dtype, device=device)
        if t.dim() == 0:
            t = t.expand(n)
        if t.dim() == 2 and t.shape == (n, m):
            return t
        return t.reshape(n, 1)

    l_t, u_t = _bound(l), _bound(u)
    if bool((l_t >= u_t).any()):
        raise ValueError("need l < u componentwise")

    # ---- initial point (strictly interior) ---------------------------------
    if X0 is None:
        both = torch.isfinite(l_t) & torch.isfinite(u_t)
        X = torch.where(both, 0.5 * (l_t + u_t),
                        torch.where(torch.isfinite(l_t), l_t + 1.0,
                                    torch.where(torch.isfinite(u_t), u_t - 1.0,
                                                torch.zeros_like(l_t))))
        X = X.expand(n, m).clone()
    else:
        X = torch.as_tensor(X0, dtype=dtype, device=device).clone()
        if X.shape != (n, m):
            raise ValueError("X0 must have shape (n, m)")
    eps_b = cfg.bound_eps * (u_t - l_t)
    lo = torch.where(torch.isfinite(l_t), l_t + eps_b, l_t)
    hi = torch.where(torch.isfinite(u_t), u_t - eps_b, u_t)
    X = torch.minimum(torch.maximum(X, lo), hi)

    Z = X.clone()
    Yd = torch.zeros_like(X)
    R = torch.full_like(X, float(cfg.rho0))
    bound = torch.full((m,), float(cfg.rbound), dtype=dtype, device=device)

    q_rel = Y.abs().amax(dim=0)  # q = -Y
    if K_t is not None:
        Kdiag = torch.diagonal(K_t).unsqueeze(1)
    else:
        Kdiag = None
    if extra_diag is not None:
        ed = torch.as_tensor(extra_diag, dtype=dtype, device=device)
        if ed.dim() == 1:
            ed = ed.reshape(n, 1)
        Kdiag = ed if Kdiag is None else Kdiag + ed

    converged = torch.zeros(m, dtype=torch.bool, device=device)
    failed = torch.zeros(m, dtype=torch.bool, device=device)
    inaccurate = torch.zeros(m, dtype=torch.bool, device=device)
    prev_rp = torch.ones(m, dtype=dtype, device=device)
    prev_rd = torch.ones(m, dtype=dtype, device=device)
    best_rd = torch.full((m,), float("inf"), dtype=dtype, device=device)
    stall_count = torch.zeros(m, dtype=torch.long, device=device)

    hist: Dict[str, List[Tensor]] = {k: [] for k in
                                     ("F", "r_prim", "r_dual", "eps_lin", "bound",
                                      "R_max", "cg_iters", "n_active")}

    if cfg.verbose:
        print(f"{'it':>4} {'F.min':>15} {'r_prim.max':>12} {'r_dual.max':>12} "
              f"{'eps.max':>10} {'bound.mean':>11} {'R.max':>10} {'cg.mean':>8} {'active':>7}")

    it = 0
    n_pcg_iters_total = 0
    while it < cfg.max_iter:
        active = ~(converged | failed | inaccurate)
        if not bool(active.any()):
            break
        shift = cfg.sigma + R
        rhs = cfg.sigma * X + R * Z - Yd + Y          # sigma x + Rz - y + Y

        if cfg.warm_start:
            x0 = X
        else:
            x0 = None

        def matvec(v: Tensor) -> Tensor:
            return _apply(K_apply, v) + shift * v

        diag = (Kdiag + shift) if Kdiag is not None else shift
        # inexact-ADMM forcing sequence: solve the linear system only as
        # accurately as the current primal/dual residuals require
        cg_floor = cfg.cg_atol if cfg.cg_atol > 0 else 0.1 * cfg.eps_abs
        cg_atol = torch.maximum(torch.full_like(prev_rp, cg_floor),
                                0.1 * torch.minimum(prev_rp, prev_rd))
        Xn, cg_iters = pcg(matvec, rhs, diag.clamp_min(torch.finfo(dtype).tiny),
                           x0=x0, tol=cfg.cg_tol, atol=cg_atol,
                           max_iter=cfg.cg_max_iter,
                           active=active, check_every=cfg.cg_check_every)
        Xn = torch.where(active.unsqueeze(0), Xn, X)
        n_pcg_iters_total += int(cg_iters[active].sum().item()) if bool(active.any()) else 0

        # z / y updates (A = I)
        Zc = torch.clamp(Xn + Yd / R, min=l_t, max=u_t)
        Ynew = Yd + R * (Xn - Zc)

        # residuals
        KX = _apply(K_apply, Xn)
        r_prim = (Xn - Zc).abs().amax(dim=0)
        r_dual = (KX - Y + Ynew).abs().amax(dim=0)
        eps_lin = (KX + shift * Xn - rhs).abs().amax(dim=0)
        F = _qp_objective_from_kx(Xn, Y, KX)
        prim_rel = torch.maximum(Xn.abs(), Zc.abs()).amax(dim=0)
        Px_rel = KX.abs().amax(dim=0)
        Aty_rel = Ynew.abs().amax(dim=0)
        tol_p = cfg.eps_abs + cfg.eps_rel * prim_rel
        tol_d = cfg.eps_abs + cfg.eps_rel * torch.maximum(
            q_rel, torch.maximum(Px_rel, Aty_rel))
        conv_new = active & (r_prim <= tol_p) & (r_dual <= tol_d)
        prev_rp = r_prim.detach()
        prev_rd = r_dual.detach()

        # numerical bound update (see NOTES.md).  With the n x n Schur form the
        # y-update error is amplified by R, so the eps-based criteria of the
        # (exact-Cholesky) reference implementation are unreliable; the default
        # "stagnation" rule lowers b when the dual residual stops improving,
        # which reduces the achievable error floor (~eps_mach * R^2).
        at_bound0 = (Zc <= l_t) | (Zc >= u_t)
        improved = r_dual < cfg.stagnation_factor * best_rd
        best_rd = torch.minimum(best_rd, r_dual.detach())
        stall_count = torch.where(improved, torch.zeros_like(stall_count),
                                  stall_count + 1)
        if cfg.guard == "stagnation":
            shrink = active & (stall_count >= cfg.stagnation_patience)
            stall_count = torch.where(shrink, torch.zeros_like(stall_count), stall_count)
        elif cfg.guard == "amplified":
            r_amp = torch.where(at_bound0, R, torch.zeros_like(R)).amax(dim=0)
            eps_eff = eps_lin * r_amp
            shrink = active & ((eps_eff * 1.01 > r_prim) | (eps_eff * 1.01 > r_dual))
        elif cfg.guard == "paper":
            shrink = active & ((eps_lin * 1.01 > r_prim) | (eps_lin * 1.01 > r_dual))
        else:
            shrink = torch.zeros_like(active)
        bound = torch.where(shrink, cfg.tau * bound, bound)
        new_inaccurate = active & ~conv_new & (bound < 1.0)
        inaccurate = inaccurate | new_inaccurate

        # dynamic weighting, using the freshly projected z
        at_bound = active & ((Zc <= l_t) | (Zc >= u_t))
        R = torch.where(at_bound,
                        torch.minimum(bound.unsqueeze(0), cfg.alpha * R),
                        torch.maximum((1.0 / bound).unsqueeze(0), R / cfg.alpha))

        if cfg.keep_history:
            hist["F"].append(F.detach().clone())
            hist["r_prim"].append(r_prim.detach().clone())
            hist["r_dual"].append(r_dual.detach().clone())
            hist["eps_lin"].append(eps_lin.detach().clone())
            hist["bound"].append(bound.detach().clone())
            hist["R_max"].append(R.amax(dim=0).detach().clone())
            hist["cg_iters"].append(cg_iters.detach().clone())
            hist["n_active"].append(active.sum().detach().clone())

        if cfg.verbose:
            with torch.no_grad():
                print(f"{it:>4} {F.min().item():>15.6e} {r_prim.max().item():>12.3e} "
                      f"{r_dual.max().item():>12.3e} {eps_lin.max().item():>10.2e} "
                      f"{bound.mean().item():>11.2e} {R.max().item():>10.2e} "
                      f"{cg_iters.float().mean().item():>8.1f} {int(active.sum()):>7d}")

        if callback is not None:
            callback(it, dict(F=F, r_prim=r_prim, r_dual=r_dual, eps_lin=eps_lin,
                              bound=bound, active=active.to(torch.float32)))

        # NaN protection
        bad = active & ~(torch.isfinite(r_prim) & torch.isfinite(r_dual))
        failed = failed | bad

        X, Z, Yd = Xn, Zc, Ynew
        converged = converged | conv_new
        it += 1

    # final residuals / objective with the last iterate
    KX = _apply(K_apply, X)
    r_prim = (X - Z).abs().amax(dim=0)
    r_dual = (KX - Y + Yd).abs().amax(dim=0)
    F = _qp_objective_from_kx(X, Y, KX)
    prim_rel = torch.maximum(X.abs(), Z.abs()).amax(dim=0)
    tol_p = cfg.eps_abs + cfg.eps_rel * prim_rel
    tol_d = cfg.eps_abs + cfg.eps_rel * torch.maximum(
        q_rel, torch.maximum(KX.abs().amax(dim=0), Yd.abs().amax(dim=0)))
    converged = (r_prim <= tol_p) & (r_dual <= tol_d)

    status = []
    for j in range(m):
        if bool(converged[j]):
            status.append("converged")
        elif bool(inaccurate[j]):
            status.append("inaccurate")
        elif bool(failed[j]):
            status.append("failed")
        else:
            status.append("max_iter")

    history: Dict[str, Tensor] = {}
    if cfg.keep_history:
        for k, v in hist.items():
            if v:
                history[k] = torch.stack(v, dim=0)

    return SuperADMMResult(X=X, Z=Z, Ydual=Yd, R=R, bound=bound, F=F,
                           r_prim=r_prim, r_dual=r_dual, converged=converged,
                           n_iter=it, n_pcg_iters_total=n_pcg_iters_total,
                           status=status, history=history)


def solve_box_qp_batch(K, Y, l, u, **kwargs) -> SuperADMMResult:
    """Convenience wrapper with keyword config overrides."""
    cfg_keys = {f.name for f in SuperADMMConfig.__dataclass_fields__.values()}
    cfg_dict = {k: kwargs.pop(k) for k in list(kwargs) if k in cfg_keys}
    X0 = kwargs.pop("X0", None)
    if kwargs:
        raise TypeError(f"unexpected arguments: {list(kwargs)}")
    return superadmm_box_qp(K, Y, l, u, X0=X0, config=SuperADMMConfig(**cfg_dict))
