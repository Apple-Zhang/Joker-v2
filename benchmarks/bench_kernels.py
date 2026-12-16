import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kernels.flash import FlashDotKernelBackend
from kernels.kernel import KernelBase, make_kernel


def measure(fn, warmup=3, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(end) for start, end in zip(starts, ends)]
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", default="rbf")
    parser.add_argument("--order", type=int, default=0)
    parser.add_argument("--n", type=int, default=510000)
    parser.add_argument("--d", type=int, default=90)
    parser.add_argument("--b", type=int, default=2048)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "tf32", "fp32"], default="bf16")
    parser.add_argument("--hoisted", action="store_true")
    parser.add_argument("--split-n", type=int, default=None)
    parser.add_argument("--warps", type=int, default=4)
    parser.add_argument("--stages", type=int, default=2)
    parser.add_argument("--keops", action="store_true")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    x = torch.randn(args.n, args.d, device=device, dtype=torch.float32)
    alpha = torch.randn(args.n, 1, device=device, dtype=torch.float32)
    gamma = args.gamma if args.gamma is not None else 1 / (2 * args.d)
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "tf32": torch.float32,
        "fp32": torch.float32,
    }
    result = {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "gamma": gamma,
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
    }
    if args.keops:
        reference = make_kernel(args.kernel, gamma=gamma, order=args.order)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        result["keops"] = measure(
            lambda: reference.kernel_matvec(x[: args.b], x, alpha),
            warmup=2,
            iters=args.iters,
        )
        result["keops"]["wall_with_compile_s"] = time.perf_counter() - t0
        result["keops"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        del reference
    else:
        backend = FlashDotKernelBackend(
            make_kernel(args.kernel, gamma=gamma, order=args.order),
            device=device,
            storage_dtype=dtype_map[args.dtype],
            allow_tf32=args.dtype != "fp32",
            block_size=args.b,
            n_target=1,
            hoisted=args.hoisted,
            split_n=args.split_n,
            num_warps=args.warps,
            num_stages=args.stages,
        ).init_training(x)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        result["flash"] = measure(
            lambda: backend.block_cross(0, args.b, alpha),
            warmup=3,
            iters=args.iters,
        )
        result["flash"]["wall_with_compile_s"] = time.perf_counter() - t0
        result["flash"]["split_n"] = args.split_n or backend.auto_split(args.b, args.n, device)
        compiled = backend.last_compiled
        result["flash"]["n_regs"] = getattr(compiled, "n_regs", None)
        result["flash"]["n_spills"] = getattr(compiled, "n_spills", None)
        result["flash"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    text = json.dumps(result, indent=2)
    print(text, flush=True)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
