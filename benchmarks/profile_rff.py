import argparse
import gc
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from criterion.collections import SquaredHinge
from data.prefetch import AsyncBlockPrefetcher
from joker import InexactJoker
from kernels.kernel import KeLaplace
from task.task import Cifar5M


LABELS = ["1_BACKEND_K_BB", "2_BACKEND_CROSS_TERM", "3_DWADMM_TOTAL", "4_BACKEND_STATE_UPDATE"]


def measure_mode(X, y, gamma, args, mode, eval_data=None):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    model = InexactJoker(
        X,
        y,
        dtype=torch.float32,
        kernel=KeLaplace(gamma),
        criterion=SquaredHinge(args.c),
        n_features=args.n_features,
        opt_blksz=args.blksz,
        data_blksz=args.blksz,
        eval_blksz=args.eval_blksz,
        device="cuda:0",
        incore=False,
        prefetch_mode=mode,
        m_chunk=args.m_chunk,
        quiet=True,
        seed=args.seed,
    )
    model.avg_alpha = model.alpha.clone()
    model.avg_beta = model.beta.clone()
    model._prof = {"n": 0}
    prefetcher = AsyncBlockPrefetcher(
        X, args.blksz, "cuda:0", mode=mode, profile=True
    )
    model._train_prefetcher = prefetcher
    warm_iters = (args.warmup + args.steps) // 2

    def step(e):
        model._fit_one_block("random", 1, 16.0)
        if e >= warm_iters:
            t = 1.0 / (e - warm_iters + 1)
            model.avg_alpha.mul_(1.0 - t).add_(model.alpha, alpha=t)
            model.avg_beta.mul_(1.0 - t).add_(model.beta, alpha=t)
        else:
            model.avg_alpha.copy_(model.alpha)
            model.avg_beta.copy_(model.beta)

    for e in range(args.warmup):
        step(e)
    torch.cuda.synchronize()
    model._component_timers = {label: [] for label in LABELS}
    prefetcher.wait_samples.clear()
    prefetcher.h2d_samples.clear()
    prefetcher.cpu_staging_stall_s = 0.0
    range_name = f"CIFAR_RFF_{mode.upper()}_25"

    def measured():
        torch.cuda.nvtx.range_push(range_name)
        start = time.perf_counter()
        for e in range(args.warmup, args.warmup + args.steps):
            step(e)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        torch.cuda.nvtx.range_pop()
        return elapsed

    profiler = None
    if args.torch_profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profiler:
            elapsed = measured()
        if args.trace_dir:
            args.trace_dir.mkdir(parents=True, exist_ok=True)
            profiler.export_chrome_trace(str(args.trace_dir / f"cifar_rff_{mode}_torch_trace.json"))
    else:
        elapsed = measured()

    components = {}
    for label in LABELS:
        samples = [start.elapsed_time(end) for start, end in model._component_timers[label]]
        components[label] = {
            "count": len(samples),
            "gpu_total_ms": sum(samples),
            "gpu_mean_ms": statistics.mean(samples),
            "gpu_median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
    timings = prefetcher.timing_ms()
    wait = timings["h2d_wait_ms"]
    copies = timings["h2d_copy_ms"]
    component_total = sum(item["gpu_total_ms"] for item in components.values())
    for item in components.values():
        item["percent_of_labeled_gpu"] = 100 * item["gpu_total_ms"] / max(component_total, 1e-30)
        item["percent_of_wall"] = 100 * item["gpu_total_ms"] / max(elapsed * 1000, 1e-30)
    wait_total = sum(wait)
    evaluation = None
    if eval_data is not None and mode == "async":
        eval_x, eval_y = eval_data
        eval_start = time.perf_counter()
        prediction = model.predict(eval_x, eval_y)
        torch.cuda.synchronize()
        prediction_s = time.perf_counter() - eval_start
        prediction_finite = bool(torch.isfinite(prediction).all().item())
        del prediction
        eval_start = time.perf_counter()
        primal, dual = model.eval_primal_dual()
        torch.cuda.synchronize()
        objective_s = time.perf_counter() - eval_start
        evaluation = {
            "prediction_s": prediction_s,
            "prediction_finite": prediction_finite,
            "primal_dual_s": objective_s,
            "primal_objective": primal,
            "dual_objective": dual,
        }
    result = {
        "mode": mode,
        "range_name": range_name,
        "wall_s": elapsed,
        "ms_per_step": elapsed * 1000 / args.steps,
        "projected_15000_train_s": elapsed * 15000 / args.steps,
        "projected_15000_total_s": elapsed * 15000 / args.steps + (
            evaluation["prediction_s"] + evaluation["primal_dual_s"] if evaluation else 0.0
        ),
        "evaluation": evaluation,
        "components": components,
        "rff_forward_mean_ms": components[LABELS[0]]["gpu_mean_ms"] + components[LABELS[1]]["gpu_mean_ms"],
        "dwadmm_mean_ms": components[LABELS[2]]["gpu_mean_ms"],
        "theta_update_mean_ms": components[LABELS[3]]["gpu_mean_ms"],
        "h2d_wait_total_ms": wait_total,
        "h2d_wait_mean_ms": statistics.mean(wait),
        "h2d_wait_percent_wall": 100 * wait_total / (elapsed * 1000),
        "h2d_wait_samples_ms": wait,
        "h2d_copy_mean_ms": statistics.mean(copies),
        "h2d_copy_samples_ms": copies,
        "cpu_staging_stall_s": prefetcher.cpu_staging_stall_s,
        "unlabeled_wall_ms_per_step": elapsed * 1000 / args.steps
        - sum(item["gpu_mean_ms"] for item in components.values())
        - statistics.mean(wait),
        "projection_precision": model.rff_backend.projection_precision,
        "cache_enabled": model.rff_backend.cache_enabled,
        "cache_bytes": model.rff_backend.psi_cache.numel() * 2 if model.rff_backend.cache_enabled else 0,
        "graph_cache_keys": [str(key) for key in model.optim.graph_cache],
        "alpha_finite": bool(torch.isfinite(model.alpha).all().item()),
        "beta_finite": bool(torch.isfinite(model.beta).all().item()),
    }
    lower, upper = model.criterion.box(model.y)
    violation = torch.maximum(lower - model.alpha, model.alpha - upper).clamp_min(0).max()
    result["box_violation"] = float(violation.item())
    result["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
    prefetcher.close()
    model._train_prefetcher = None
    model._prefetch_queue.clear()
    print(json.dumps(result, indent=2), flush=True)
    del model, prefetcher
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["async", "sync", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--blksz", type=int, default=2048)
    parser.add_argument("--eval_blksz", type=int, default=4096)
    parser.add_argument("--n-features", type=int, default=100000)
    parser.add_argument("--m-chunk", type=int, default=16384)
    parser.add_argument("--c", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-profile", action="store_true")
    parser.add_argument("--measure-eval", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    load_start = time.perf_counter()
    task = Cifar5M()
    X, y = task.X_train, task.y_train
    eval_data = (task.X_test, task.y_test) if args.measure_eval else None
    pairwise = torch.pdist(X[:10000])
    gamma = pairwise.square_().mean().reciprocal().item()
    del pairwise, task
    gc.collect()
    prep_s = time.perf_counter() - load_start
    print(f"CIFAR ready gamma={gamma:.9g} prep_s={prep_s:.3f}", flush=True)
    modes = ("sync", "async") if args.mode == "both" else (args.mode,)
    results = []
    for mode in modes:
        results.append(measure_mode(X, y, gamma, args, mode, eval_data=eval_data))
        gc.collect()
        torch.cuda.empty_cache()
    payload = {
        "config": vars(args),
        "gamma": gamma,
        "data_prep_s": prep_s,
        "data_prep_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "results": results,
    }
    text = json.dumps(payload, indent=2, default=str)
    print(text, flush=True)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
