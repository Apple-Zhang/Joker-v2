import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from optim.superadmm_qp import (
    GraphedDWADMM,
    SuperADMMConfig,
    solve_cholesky_box_qp,
    superadmm_box_qp,
)


def make_qp(b, m, lam=2.0 ** -7, device="cuda"):
    torch.manual_seed(0)
    x = torch.randn(b, 90, device=device, dtype=torch.float32)
    K = torch.exp(-torch.cdist(x, x).square() / (2 * 90))
    labels = torch.where(torch.randn(b, m, device=device) > 0, 1.0, -1.0)
    cap = 1 / lam
    lower = torch.where(labels > 0, 0.0, -cap * torch.ones_like(labels))
    upper = torch.where(labels > 0, cap * torch.ones_like(labels), 0.0)
    Y = labels + 0.5 * torch.randn(b, m, device=device)
    X0 = torch.zeros(b, m, device=device)
    hessian = torch.full_like(Y, lam)
    return K, Y, lower, upper, X0, hessian, lam


def measure(fn, warmup=3, iters=15):
    for _ in range(warmup):
        result = fn()
    samples = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }, result


def summarize(result, f_ref, f0, Q, Y):
    f = result.best_f
    summary = {
        "iterations": result.n_iter,
        "pcg_iterations": result.n_pcg_iters_total,
        "objective": f.max().item(),
        "best_f": f.tolist(),
    }
    if f_ref is not None:
        summary["true_eps"] = ((f - f_ref) / (f0 - f_ref).clamp_min(1e-12)).max().item()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, default=2048)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--cg-steps", type=int, default=10)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--compile-pcg", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    K, Y, lower, upper, X0, hessian, lam = make_qp(args.b, args.m)
    Q = K + lam * torch.eye(args.b, device="cuda")
    f0 = 0.5 * (X0 * (Q @ X0)).sum(0) - (Y * X0).sum(0)
    if args.skip_reference:
        f_ref = None
    else:
        reference_cfg = SuperADMMConfig(
            max_iter=100, window=4, eps_target=1e-6, use_graph=False
        )
        reference = solve_cholesky_box_qp(
            K, Y, lower, upper, X0, reference_cfg, hessian, lam
        )
        f_ref = reference.best_f
        print(f"reference iterations={reference.n_iter} f={f_ref.max().item():.9e}", flush=True)
    result = {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device": torch.cuda.get_device_name(0),
        "lambda": lam,
        "qdiag_mean": torch.diagonal(Q).mean().item(),
    }
    eager_cfg = SuperADMMConfig(
        max_iter=60, window=args.window, cg_steps=args.cg_steps, use_graph=False
    )
    timing, eager = measure(lambda: superadmm_box_qp(
        K, Y, lower, upper, X0=X0, config=eager_cfg, extra_diag=hessian, mu_low=lam
    ), warmup=2, iters=args.iters)
    result["eager"] = {**timing, **summarize(eager, f_ref, f0, Q, Y)}
    torch.cuda.synchronize()
    capture_start = time.perf_counter()
    graph = GraphedDWADMM(
        args.b, args.m, window=args.window, cg_steps=args.cg_steps, device="cuda",
        compile_pcg=args.compile_pcg,
    )
    torch.cuda.synchronize()
    result["capture_s"] = time.perf_counter() - capture_start
    timing, graphed = measure(lambda: graph.solve(
        K, Y, lower, upper, X0, lam, max_iter=60, extra_diag=hessian
    ), warmup=3, iters=args.iters)
    result["graph"] = {**timing, **summarize(graphed, f_ref, f0, Q, Y)}
    text = json.dumps(result, indent=2)
    print(text, flush=True)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
