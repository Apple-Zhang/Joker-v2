from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor


KLike = Union[Tensor, Callable[[Tensor], Tensor]]


def _apply(K, value):
    return K(value) if callable(K) else K @ value


def projected_gradient(X, G, lower, upper):
    return X - torch.clamp(X - G, min=lower, max=upper)


def qp_objective(X, Y, K):
    return _qp_objective_from_kx(X, Y, _apply(K, X))


def _qp_objective_from_kx(X, Y, KX):
    return 0.5 * (X * KX).sum(dim=0) - (Y * X).sum(dim=0)


def eisenstat_walker_eta(r0_norm, eta_max=0.25):
    return torch.minimum(
        r0_norm.new_tensor(float(eta_max)), torch.sqrt(r0_norm.clamp_min(0.0))
    )


def _pcg_atol(atol, m, dtype, device):
    if isinstance(atol, Tensor):
        value = atol.to(device=device, dtype=dtype).reshape(-1)
        return value.expand(m) if value.numel() == 1 else value
    return torch.full((m,), float(atol), dtype=dtype, device=device)


def _pcg_crit(r0_norm, eta_max, atol):
    atol = _pcg_atol(atol, r0_norm.numel(), r0_norm.dtype, r0_norm.device)
    eta = eisenstat_walker_eta(r0_norm.reshape(-1), eta_max)
    return torch.maximum(atol, eta * r0_norm.reshape(-1)).reshape_as(r0_norm)


def pcg_single(
    matvec,
    b,
    diag,
    x0=None,
    tol=0.0,
    atol=0.0,
    max_iter=200,
    active=None,
    check_every=1,
):
    tiny = torch.finfo(b.dtype).tiny
    if active is not None and not bool(active.reshape(-1)[0]):
        return (
            torch.zeros_like(b) if x0 is None else x0.clone(),
            torch.zeros(1, dtype=torch.long, device=b.device),
        )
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
        if (
            check_every > 0
            and (it + 1) % check_every == 0
            and not bool(torch.sqrt(rr) > crit)
        ):
            break
    return p, torch.full((1,), n_iter, dtype=torch.long, device=b.device)


def pcg_batch(
    matvec,
    b,
    diag,
    x0=None,
    tol=0.0,
    atol=0.0,
    max_iter=200,
    active=None,
    check_every=1,
):
    n, m = b.shape
    tiny = torch.finfo(b.dtype).tiny
    p = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(p) if x0 is not None else b.clone()
    z = r / diag
    d = z.clone()
    rr = (r * r).sum(dim=0)
    rz = (r * z).sum(dim=0)
    crit = _pcg_crit(torch.sqrt(rr).detach(), tol, atol)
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
        rr = torch.where(run, (r * r).sum(dim=0), rr)
        rz = torch.where(run, rz_new, rz)
        iters += run.long()
        done |= torch.sqrt(rr) <= crit
    return p, iters


def pcg(matvec, b, diag, **kwargs):
    if b.shape[1] == 1:
        return pcg_single(matvec, b, diag, **kwargs)
    return pcg_batch(matvec, b, diag, **kwargs)


@dataclass
class SuperADMMConfig:
    alpha: float = 8.0
    sigma: float = 1e-6
    rho0: float = 1.0
    rbound: float = 1e4
    guard: str = "stagnation"
    stagnation_patience: int = 4
    stagnation_factor: float = 0.9
    tau: float = 0.5
    eps_abs: float = 1e-8
    eps_rel: float = 0.0
    max_iter: int = 60
    stop_mode: str = "eps_cert"
    eps_target: float = 0.25
    cg_tol: float = 0.25
    cg_atol: float = 0.0
    cg_max_iter: int = 10
    cg_steps: Optional[int] = 10
    cg_check_every: int = 1
    window: int = 4
    warm_start: bool = True
    bound_eps: float = 0.0
    use_graph: bool = True
    compile_pcg: bool = True
    keep_history: bool = False
    collect_stats: bool = False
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
    r_dual: Optional[Tensor]
    converged: Tensor
    n_iter: int
    n_pcg_iters_total: int = 0
    status: List[str] = field(default_factory=list)
    history: Dict[str, Tensor] = field(default_factory=dict)
    Z_best: Optional[Tensor] = None
    best_f: Optional[Tensor] = None
    eps_cert: Optional[Tensor] = None


def _bound(value, n, m, dtype, device):
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.dim() == 0:
        return value.expand(n, m)
    if value.shape == (n, m):
        return value
    return value.reshape(n, 1).expand(n, m)


def _diag(value, n, m, dtype, device):
    if value is None:
        return torch.zeros((n, m), dtype=dtype, device=device)
    return _bound(value, n, m, dtype, device).contiguous()


def _initial_point(X0, lower, upper, bound_eps):
    n, m = lower.shape
    if X0 is None:
        both = torch.isfinite(lower) & torch.isfinite(upper)
        X = torch.where(
            both,
            0.5 * (lower + upper),
            torch.where(
                torch.isfinite(lower),
                lower + 1.0,
                torch.where(torch.isfinite(upper), upper - 1.0, torch.zeros_like(lower)),
            ),
        )
    else:
        X = torch.as_tensor(X0, dtype=lower.dtype, device=lower.device).clone()
        if X.shape != (n, m):
            raise ValueError("X0 must have shape (n,m)")
    if bound_eps > 0:
        both = torch.isfinite(lower) & torch.isfinite(upper)
        margin = bound_eps * torch.where(both, upper - lower, torch.zeros_like(lower))
        lower = lower + margin
        upper = upper - margin
    return torch.clamp(X, min=lower, max=upper)


def _fixed_pcg(K, hessian, shift, rhs, X, Qdiag, cg_steps):
    tiny = torch.finfo(X.dtype).tiny
    p = X.clone()
    r = rhs - (K @ p + (hessian + shift) * p)
    inv_diag = (Qdiag + shift).clamp_min(tiny).reciprocal()
    z = r * inv_diag
    d = z.clone()
    rz = (r * z).sum(dim=0)
    for _ in range(cg_steps):
        Bd = K @ d + (hessian + shift) * d
        dBd = (d * Bd).sum(dim=0)
        valid = dBd.abs() > tiny
        denominator = torch.where(valid, dBd, torch.ones_like(dBd))
        step = torch.where(valid, rz / denominator, torch.zeros_like(rz))
        p.addcmul_(d, step.unsqueeze(0))
        r.addcmul_(Bd, -step.unsqueeze(0))
        z = r * inv_diag
        rz_new = (r * z).sum(dim=0)
        valid_rz = rz.abs() > tiny
        denominator = torch.where(valid_rz, rz, torch.ones_like(rz))
        beta = torch.where(valid_rz, rz_new / denominator, torch.zeros_like(rz))
        d = torch.addcmul(z, beta.unsqueeze(0), d)
        rz = rz_new
    return p


def compute_eps_cert(Q, Y, Z, Ydual, lower, upper, f0, mu_low, extra_diag=None):
    QZ = Q @ Z if extra_diag is None else Q @ Z + extra_diag * Z
    fZ = _qp_objective_from_kx(Z, Y, QZ)
    decrease = f0 - fZ
    nu = torch.where(
        ((Z >= upper) & (Ydual > 0)) | ((Z <= lower) & (Ydual < 0)),
        Ydual,
        torch.zeros_like(Ydual),
    )
    residual = QZ - Y + nu
    residual2 = (residual * residual).sum(dim=0)
    safe_decrease = torch.where(decrease > 0, decrease, torch.ones_like(decrease))
    ratio = 2.0 * residual2 / (float(mu_low) * safe_decrease)
    eps = torch.where(
        decrease > 0,
        torch.clamp(ratio, max=1.0),
        torch.where(residual2 == 0, torch.zeros_like(decrease), torch.ones_like(decrease)),
    )
    return eps, fZ


def _update_best(best_f, best_Z, fZ, Z):
    better = (fZ < best_f) & torch.isfinite(fZ) & torch.isfinite(Z).all(dim=0)
    best_f = torch.where(better, fZ, best_f)
    best_Z = torch.where(better.unsqueeze(0), Z, best_Z)
    return best_f, best_Z


def _status(converged, failed, max_iter):
    status = []
    for j in range(converged.numel()):
        if bool(converged[j]):
            status.append("converged")
        elif bool(failed[j]):
            status.append("failed")
        else:
            status.append("max_iter")
    return status


def _history_stack(history):
    return {key: torch.stack(value) for key, value in history.items() if value}


def _solve_eager(K, Y, lower, upper, X0, config, extra_diag, mu_low):
    n, m = Y.shape
    dtype, device = Y.dtype, Y.device
    lower = _bound(lower, n, m, dtype, device)
    upper = _bound(upper, n, m, dtype, device)
    hessian = _diag(extra_diag, n, m, dtype, device)
    X = _initial_point(X0, lower, upper, config.bound_eps)
    Z = X.clone()
    Ydual = torch.zeros_like(X)
    R = torch.full_like(X, config.rho0)
    bound = torch.full((m,), config.rbound, dtype=dtype, device=device)
    Qdiag = torch.diagonal(K).unsqueeze(1) + hessian
    f0 = _qp_objective_from_kx(X, Y, K @ X + hessian * X)
    best_f, best_Z = f0.clone(), X.clone()
    converged = torch.zeros(m, dtype=torch.bool, device=device)
    failed = torch.zeros_like(converged)
    eps_cert = torch.ones(m, dtype=dtype, device=device)
    r_prim = torch.full((m,), float("inf"), dtype=dtype, device=device)
    r_dual = None
    best_rd = torch.full((m,), float("inf"), dtype=dtype, device=device)
    stalls = torch.zeros(m, dtype=torch.long, device=device)
    history = {key: [] for key in ("F", "r_prim", "r_dual", "eps_cert", "R_max", "bound")}
    n_pcg = 0
    cg_steps = config.cg_steps or config.cg_max_iter
    it = 0
    for it in range(1, config.max_iter + 1):
        shift = config.sigma + R
        rhs = config.sigma * X + R * Z - Ydual + Y
        if config.stop_mode == "kkt":
            matvec = lambda value: K @ value + (hessian + shift) * value
            X, cg_iters = pcg(
                matvec,
                rhs,
                (Qdiag + shift).clamp_min(torch.finfo(dtype).tiny),
                x0=X if config.warm_start else None,
                tol=config.cg_tol,
                atol=config.cg_atol or 0.1 * config.eps_abs,
                max_iter=config.cg_max_iter,
                check_every=config.cg_check_every,
            )
            if config.collect_stats:
                n_pcg += int(cg_iters.sum().item())
        else:
            X = _fixed_pcg(K, hessian, shift, rhs, X, Qdiag, cg_steps)
            n_pcg += cg_steps * m
        Z = torch.clamp(X + Ydual / R, min=lower, max=upper)
        Ydual = Ydual + R * (X - Z)
        if config.stop_mode == "kkt":
            KX = K @ X + hessian * X
            r_prim = (X - Z).abs().amax(dim=0)
            r_dual = (KX - Y + Ydual).abs().amax(dim=0)
            prim_rel = torch.maximum(X.abs(), Z.abs()).amax(dim=0)
            dual_rel = torch.maximum(
                Y.abs().amax(dim=0), torch.maximum(KX.abs().amax(dim=0), Ydual.abs().amax(dim=0))
            )
            converged = (r_prim <= config.eps_abs + config.eps_rel * prim_rel) & (
                r_dual <= config.eps_abs + config.eps_rel * dual_rel
            )
            improved = r_dual < config.stagnation_factor * best_rd
            best_rd = torch.minimum(best_rd, r_dual.detach())
            stalls = torch.where(improved, torch.zeros_like(stalls), stalls + 1)
            if config.guard == "stagnation":
                shrink = stalls >= config.stagnation_patience
                stalls = torch.where(shrink, torch.zeros_like(stalls), stalls)
                bound = torch.where(shrink, config.tau * bound, bound)
        at_bound = (Z <= lower) | (Z >= upper)
        R = torch.where(
            at_bound,
            torch.minimum(bound.unsqueeze(0), config.alpha * R),
            torch.maximum((1.0 / bound).unsqueeze(0), R / config.alpha),
        )
        check = it % config.window == 0 or it == config.max_iter
        if check:
            if mu_low is not None:
                eps_cert, fZ = compute_eps_cert(
                    K, Y, Z, Ydual, lower, upper, f0, mu_low, extra_diag=hessian
                )
            else:
                QZ = K @ Z + hessian * Z
                fZ = _qp_objective_from_kx(Z, Y, QZ)
            best_f, best_Z = _update_best(best_f, best_Z, fZ, Z)
            if config.stop_mode == "eps_cert":
                converged = eps_cert <= config.eps_target
            failed = ~torch.isfinite(Z).all(dim=0)
            if config.keep_history:
                history["F"].append(fZ.detach().clone())
                history["r_prim"].append(r_prim.detach().clone())
                history["r_dual"].append(
                    (r_dual if r_dual is not None else torch.full_like(r_prim, float("nan"))).detach().clone()
                )
                history["eps_cert"].append(eps_cert.detach().clone())
                history["R_max"].append(R.amax(dim=0).detach().clone())
                history["bound"].append(bound.detach().clone())
            if config.verbose:
                print(
                    f"it={it} f={best_f.max().item():.6e} eps={eps_cert.max().item():.3e} "
                    f"R={R.max().item():.3e}"
                )
            if bool(converged.all()):
                break
    r_prim = (X - Z).abs().amax(dim=0)
    if config.collect_stats and r_dual is None:
        r_dual = (K @ X + hessian * X - Y + Ydual).abs().amax(dim=0)
    return SuperADMMResult(
        X=X,
        Z=Z,
        Z_best=torch.clamp(best_Z, min=lower, max=upper),
        Ydual=Ydual,
        R=R,
        bound=bound,
        F=best_f,
        best_f=best_f,
        r_prim=r_prim,
        r_dual=r_dual,
        converged=converged,
        n_iter=it,
        n_pcg_iters_total=n_pcg,
        status=_status(converged, failed, config.max_iter) if config.collect_stats else [],
        history=_history_stack(history),
        eps_cert=eps_cert,
    )


class GraphedDWADMM:
    def __init__(
        self,
        b,
        m,
        window=4,
        cg_steps=10,
        alpha_grow=8.0,
        sigma=1e-6,
        rho0=1.0,
        rbound=1e4,
        device="cuda",
        dtype=torch.float32,
        compile_pcg=False,
    ):
        self.b, self.m = b, m
        self.window = window
        self.cg_steps = cg_steps
        self.alpha = alpha_grow
        self.sigma = sigma
        self.rho0 = rho0
        self.rbound = rbound
        self.device = torch.device(device)
        self.dtype = dtype
        self.K = torch.zeros(b, b, dtype=dtype, device=device)
        self.hessian = torch.zeros(b, m, dtype=dtype, device=device)
        self.Qdiag = torch.zeros(b, m, dtype=dtype, device=device)
        self.Y = torch.zeros(b, m, dtype=dtype, device=device)
        self.lower = torch.zeros(b, m, dtype=dtype, device=device)
        self.upper = torch.zeros(b, m, dtype=dtype, device=device)
        self.X = torch.zeros(b, m, dtype=dtype, device=device)
        self.Z = torch.zeros(b, m, dtype=dtype, device=device)
        self.Ydual = torch.zeros(b, m, dtype=dtype, device=device)
        self.R = torch.ones(b, m, dtype=dtype, device=device)
        self.best_f = torch.zeros(m, dtype=dtype, device=device)
        self.best_Z = torch.zeros(b, m, dtype=dtype, device=device)
        self.bound = torch.full((m,), rbound, dtype=dtype, device=device)
        self.compile_pcg = compile_pcg
        pcg_fn = torch.compile(_fixed_pcg, fullgraph=True) if compile_pcg else _fixed_pcg

        def body():
            for _ in range(window):
                shift = sigma + self.R
                rhs = sigma * self.X + self.R * self.Z - self.Ydual + self.Y
                self.X.copy_(
                    pcg_fn(
                        self.K, self.hessian, shift, rhs, self.X, self.Qdiag, cg_steps
                    )
                )
                self.Z.copy_(
                    torch.clamp(self.X + self.Ydual / self.R, min=self.lower, max=self.upper)
                )
                self.Ydual.add_(self.R * (self.X - self.Z))
                at_bound = (self.Z <= self.lower) | (self.Z >= self.upper)
                self.R.copy_(torch.where(
                    at_bound,
                    torch.clamp(self.R * alpha_grow, max=rbound),
                    torch.clamp(self.R / alpha_grow, min=1.0 / rbound),
                ))

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                body()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            body()

    def solve(
        self,
        Q,
        Y,
        lower,
        upper,
        X0,
        mu_low,
        eps_target=0.25,
        max_iter=60,
        rho0=None,
        extra_diag=None,
        collect_stats=False,
    ):
        if max_iter % self.window:
            raise ValueError("GraphedDWADMM requires max_iter to be a multiple of window")
        lower = _bound(lower, self.b, self.m, self.dtype, self.device)
        upper = _bound(upper, self.b, self.m, self.dtype, self.device)
        initial = _initial_point(X0, lower, upper, 0.0)
        self.K.copy_(Q)
        if extra_diag is None:
            self.hessian.zero_()
        else:
            self.hessian.copy_(_diag(extra_diag, self.b, self.m, self.dtype, self.device))
        self.Qdiag.copy_(torch.diagonal(self.K).unsqueeze(1) + self.hessian)
        self.Y.copy_(Y)
        self.lower.copy_(lower)
        self.upper.copy_(upper)
        self.X.copy_(initial)
        self.Z.copy_(initial)
        self.Ydual.zero_()
        self.R.fill_(self.rho0 if rho0 is None else rho0)
        f0 = _qp_objective_from_kx(
            self.X, self.Y, self.K @ self.X + self.hessian * self.X
        )
        self.best_f.copy_(f0)
        self.best_Z.copy_(initial)
        eps = torch.ones(self.m, dtype=self.dtype, device=self.device)
        converged = torch.zeros(self.m, dtype=torch.bool, device=self.device)
        iterations = 0
        for window in range(1, (max_iter + self.window - 1) // self.window + 1):
            self.graph.replay()
            iterations = min(window * self.window, max_iter)
            eps, fZ = compute_eps_cert(
                self.K,
                self.Y,
                self.Z,
                self.Ydual,
                self.lower,
                self.upper,
                f0,
                mu_low,
                extra_diag=self.hessian,
            )
            better = (fZ < self.best_f) & torch.isfinite(fZ) & torch.isfinite(self.Z).all(dim=0)
            self.best_f.copy_(torch.where(better, fZ, self.best_f))
            self.best_Z.copy_(torch.where(better.unsqueeze(0), self.Z, self.best_Z))
            converged = eps <= eps_target
            if bool(converged.all()) or iterations >= max_iter:
                break
        r_prim = (self.X - self.Z).abs().amax(dim=0)
        r_dual = None
        if collect_stats:
            r_dual = (
                self.K @ self.X + self.hessian * self.X - self.Y + self.Ydual
            ).abs().amax(dim=0)
        return SuperADMMResult(
            X=self.X,
            Z=self.Z,
            Z_best=torch.clamp(self.best_Z, min=self.lower, max=self.upper),
            Ydual=self.Ydual,
            R=self.R,
            bound=self.bound,
            F=self.best_f,
            best_f=self.best_f,
            r_prim=r_prim,
            r_dual=r_dual,
            converged=converged,
            n_iter=iterations,
            n_pcg_iters_total=iterations * self.cg_steps * self.m,
            status=_status(converged, ~torch.isfinite(self.Z).all(dim=0), max_iter) if collect_stats else [],
            eps_cert=eps,
        )


def solve_cholesky_box_qp(K, Y, lower, upper, X0, config, extra_diag, mu_low):
    n, m = Y.shape
    dtype, device = Y.dtype, Y.device
    lower = _bound(lower, n, m, dtype, device)
    upper = _bound(upper, n, m, dtype, device)
    hessian = _diag(extra_diag, n, m, dtype, device)
    X = _initial_point(X0, lower, upper, config.bound_eps)
    Z = X.clone()
    Ydual = torch.zeros_like(X)
    R = torch.full_like(X, config.rho0)
    f0 = _qp_objective_from_kx(X, Y, K @ X + hessian * X)
    best_f, best_Z = f0.clone(), X.clone()
    eps = torch.ones(m, dtype=dtype, device=device)
    converged = torch.zeros(m, dtype=torch.bool, device=device)
    Q = K + torch.diag_embed(hessian[:, 0]) if m == 1 else None
    if m > 1:
        Q = K.unsqueeze(0).expand(m, n, n).contiguous()
        indices = torch.arange(n, device=device)
        Q[:, indices, indices] += hessian.T
    it = 0
    for it in range(1, config.max_iter + 1):
        shift = config.sigma + R
        rhs = config.sigma * X + R * Z - Ydual + Y
        if m == 1:
            A = Q.clone()
            A.diagonal().add_(shift[:, 0])
            factor = torch.linalg.cholesky(A)
            X = torch.cholesky_solve(rhs, factor)
        else:
            A = Q.clone()
            indices = torch.arange(n, device=device)
            A[:, indices, indices] += shift.T
            factor = torch.linalg.cholesky(A)
            X = torch.cholesky_solve(rhs.T.unsqueeze(-1), factor).squeeze(-1).T
        Z = torch.clamp(X + Ydual / R, min=lower, max=upper)
        Ydual = Ydual + R * (X - Z)
        at_bound = (Z <= lower) | (Z >= upper)
        R = torch.where(
            at_bound,
            torch.clamp(R * config.alpha, max=config.rbound),
            torch.clamp(R / config.alpha, min=1.0 / config.rbound),
        )
        if it % config.window == 0 or it == config.max_iter:
            eps, fZ = compute_eps_cert(
                K, Y, Z, Ydual, lower, upper, f0, mu_low, extra_diag=hessian
            )
            best_f, best_Z = _update_best(best_f, best_Z, fZ, Z)
            converged = eps <= config.eps_target
            if bool(converged.all()):
                break
    r_prim = (X - Z).abs().amax(dim=0)
    if config.collect_stats and r_dual is None:
        r_dual = (K @ X + hessian * X - Y + Ydual).abs().amax(dim=0)
    return SuperADMMResult(
        X=X,
        Z=Z,
        Z_best=torch.clamp(best_Z, min=lower, max=upper),
        Ydual=Ydual,
        R=R,
        bound=torch.full((m,), config.rbound, dtype=dtype, device=device),
        F=best_f,
        best_f=best_f,
        r_prim=r_prim,
        r_dual=None,
        converged=converged,
        n_iter=it,
        n_pcg_iters_total=0,
        status=[],
        eps_cert=eps,
    )


def superadmm_box_qp(
    K,
    Y,
    lower,
    upper,
    X0=None,
    config=None,
    callback=None,
    extra_diag=None,
    mu_low=None,
    graph_cache=None,
    main_block_size=None,
):
    config = config or SuperADMMConfig()
    if config.stop_mode not in ("eps_cert", "kkt"):
        raise ValueError("stop_mode must be 'eps_cert' or 'kkt'")
    if config.stop_mode == "eps_cert" and (mu_low is None or mu_low <= 0):
        raise ValueError("eps_cert requires a positive mu_low")
    if not isinstance(Y, Tensor) or Y.dim() != 2:
        raise ValueError("Y must be a rank-2 tensor")
    if not isinstance(K, Tensor):
        raise TypeError("Joker-v2 QP solvers require a materialized dense K tensor")
    n, m = Y.shape
    can_graph = (
        config.stop_mode == "eps_cert"
        and config.use_graph
        and Y.is_cuda
        and Y.dtype == torch.float32
        and config.max_iter % config.window == 0
        and (main_block_size is None or n == main_block_size)
    )
    if can_graph and graph_cache is not None:
        key = (
            n, m, Y.dtype, config.window, config.cg_steps or config.cg_max_iter,
            Y.device.index, config.alpha, config.sigma, config.rho0, config.rbound,
            config.compile_pcg,
        )
        graph = graph_cache.get(key)
        if graph is None:
            graph = GraphedDWADMM(
                n,
                m,
                window=config.window,
                cg_steps=config.cg_steps or config.cg_max_iter,
                alpha_grow=config.alpha,
                sigma=config.sigma,
                rho0=config.rho0,
                rbound=config.rbound,
                device=Y.device,
                dtype=Y.dtype,
                compile_pcg=config.compile_pcg,
            )
            graph_cache[key] = graph
        return graph.solve(
            K,
            Y,
            lower,
            upper,
            X0,
            mu_low,
            eps_target=config.eps_target,
            max_iter=config.max_iter,
            extra_diag=extra_diag,
            collect_stats=config.collect_stats,
        )
    if main_block_size is not None and n != main_block_size and config.stop_mode == "eps_cert":
        return solve_cholesky_box_qp(K, Y, lower, upper, X0, config, extra_diag, mu_low)
    return _solve_eager(K, Y, lower, upper, X0, config, extra_diag, mu_low)


def solve_box_qp_batch(K, Y, lower, upper, **kwargs):
    cfg_keys = set(SuperADMMConfig.__dataclass_fields__)
    cfg = {key: kwargs.pop(key) for key in list(kwargs) if key in cfg_keys}
    X0 = kwargs.pop("X0", None)
    return superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=SuperADMMConfig(**cfg), **kwargs
    )
