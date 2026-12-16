import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from joker import Joker
from run_config import RuntimeConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--criterion", default="huber")
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--cg-steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--mode", choices=["torch", "nsys"], default="torch")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--trace", type=Path, default=None)
    args = parser.parse_args()
    cli = [
        "--dataset", "msd", "--criterion", args.criterion, "--c", "1",
        "--delta_huber", str(args.delta), "--kernel", "rbf", "--n_rff", "-1",
        "--blksz", "2048", "--max_iter", "1", "--cg-steps", str(args.cg_steps),
        "--compile-pcg", "--verbose_freq", "0",
    ]
    rc = RuntimeConfig(cli)
    cfg = rc.full_config()
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    task = rc.get_task()
    X, y, _, _ = task.load_data()
    sig2 = torch.mean(torch.pdist(X[:10000]) ** 2)
    kernel = rc.get_kernel(gamma=1 / sig2, d=90)
    model = Joker(
        X, y, dtype=torch.float32, kernel=kernel, criterion=rc.get_criterion(),
        device="cuda:0", opt_blksz=2048, data_blksz=2048,
        **rc.model_kwargs(), quiet=True,
    )
    model.avg_alpha = model.alpha.clone()
    model.avg_beta = model.beta.clone()
    model._prof = {"n": 0}

    def step(e):
        model._fit_one_block("random", 1, 16.0)
        if e >= 5:
            t = 1.0 / (e - 5 + 1)
            model.avg_alpha.mul_(1 - t).add_(model.alpha, alpha=t)
            model.avg_beta.mul_(1 - t).add_(model.beta, alpha=t)
        else:
            model.avg_alpha.copy_(model.alpha)
            model.avg_beta.copy_(model.beta)

    for e in range(args.warmup):
        step(e)
    torch.cuda.synchronize()
    labels = ["1_BACKEND_K_BB", "2_BACKEND_CROSS_TERM", "3_DWADMM_TOTAL", "4_BACKEND_STATE_UPDATE"]
    model._component_timers = {label: [] for label in labels}
    result = {"config": vars(args), "device": torch.cuda.get_device_name(0)}
    if args.mode == "torch":
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            start = time.perf_counter()
            for e in range(args.warmup, args.warmup + args.steps):
                step(e)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        if args.trace:
            prof.export_chrome_trace(str(args.trace))
        events = prof.key_averages()
        components = {}
        for label in labels:
            samples = [start.elapsed_time(end) for start, end in model._component_timers[label]]
            matches = [event for event in events if event.key == label]
            if samples:
                components[label] = {
                    "count": len(samples),
                    "gpu_total_ms": sum(samples),
                    "gpu_mean_ms": statistics.mean(samples),
                    "gpu_median_ms": statistics.median(samples),
                    "samples_ms": samples,
                    "profiler_cpu_total_ms": matches[0].cpu_time_total / 1000 if matches else None,
                }
        result["wall_s"] = elapsed
        result["ms_per_step"] = elapsed * 1000 / args.steps
        result["components"] = components
        component_total = sum(item["gpu_total_ms"] for item in components.values())
        for item in components.values():
            item["percent_of_labeled_gpu"] = 100 * item["gpu_total_ms"] / max(component_total, 1e-30)
            item["percent_of_wall"] = 100 * item["gpu_total_ms"] / 1000 / elapsed
        result["unlabeled_wall_ms_per_step"] = result["ms_per_step"] - sum(
            item["gpu_mean_ms"] for item in components.values()
        )
        result["peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
    else:
        torch.cuda.nvtx.range_push("STEADY_STATE_25")
        start = time.perf_counter()
        for e in range(args.warmup, args.warmup + args.steps):
            step(e)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        torch.cuda.nvtx.range_pop()
        result["wall_s"] = elapsed
        result["ms_per_step"] = elapsed * 1000 / args.steps
    text = json.dumps(result, indent=2, default=str)
    print(text, flush=True)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
