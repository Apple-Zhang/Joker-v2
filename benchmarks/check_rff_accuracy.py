import argparse
import gc
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kernels.kernel import KeLaplace, KeRBF
from kernels.rff import ChunkedRFFBackend
from task.task import Cifar5M


def relative(actual, expected):
    return (
        torch.linalg.vector_norm(actual.double() - expected)
        / torch.linalg.vector_norm(expected).clamp_min(1e-300)
    ).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", choices=["lap", "rbf"], default="lap")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--n-features", type=int, default=100000)
    parser.add_argument("--m-chunk", type=int, default=16384)
    parser.add_argument("--n-target", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    task = Cifar5M()
    x = task.X_train[: args.rows].clone()
    pairwise = torch.pdist(task.X_train[:10000])
    gamma = pairwise.square_().mean().reciprocal().item()
    del pairwise, task
    gc.collect()
    x = x.cuda()
    torch.manual_seed(args.seed)
    kernel = KeLaplace(gamma) if args.kernel == "lap" else KeRBF(gamma)
    backend = ChunkedRFFBackend(
        kernel,
        dim=x.size(1),
        n_features=args.n_features,
        block_size=args.rows,
        workspace_rows=args.rows,
        n_target=args.n_target,
        m_chunk=args.m_chunk,
        projection_precision="fp32",
    )
    theta = torch.randn(args.n_features, args.n_target, device="cuda")
    delta = 0.1 * torch.randn(args.rows, args.n_target, device="cuda")
    expected_gram = torch.zeros((args.rows, args.rows), dtype=torch.float64, device="cuda")
    expected_cross = torch.zeros((args.rows, args.n_target), dtype=torch.float64, device="cuda")
    expected_update = torch.zeros(
        (args.n_features, args.n_target), dtype=torch.float64, device="cuda"
    )
    scale = math.sqrt(2.0 / args.n_features)
    phase_abs_max = 0.0
    golden_last_phase = None
    for start in range(0, args.n_features, args.m_chunk):
        end = min(start + args.m_chunk, args.n_features)
        phase = torch.mm(x.double(), backend.weight[start:end].double().T)
        phase_abs_max = max(phase_abs_max, phase.abs().max().item())
        phase.add_(backend.bias[start:end].double()).cos_().mul_(scale)
        expected_gram.addmm_(phase, phase.T)
        expected_cross.addmm_(phase, theta[start:end].double())
        expected_update[start:end].addmm_(phase.T, delta.double())
        golden_last_phase = phase
    results = []
    for precision in ("fp32", "tf32"):
        backend.projection_tf32 = precision == "tf32"
        gram, cross = backend.forward_train(x, theta)
        actual_theta = theta.clone()
        backend.update_theta(actual_theta, delta, x=x)
        item = {
            "precision": precision,
            "gram_rel_l2": relative(gram, expected_gram),
            "cross_rel_l2": relative(cross, expected_cross),
            "theta_update_rel_l2": relative(actual_theta, theta.double() + expected_update),
            "last_chunk_cos_rel_l2": relative(backend.phase[: args.rows, : golden_last_phase.size(1)], golden_last_phase),
            "gram_finite": bool(torch.isfinite(gram).all().item()),
            "cross_finite": bool(torch.isfinite(cross).all().item()),
            "theta_finite": bool(torch.isfinite(actual_theta).all().item()),
        }
        item["passes_1e-3"] = max(
            item["gram_rel_l2"], item["cross_rel_l2"], item["theta_update_rel_l2"]
        ) < 1e-3
        results.append(item)
        print(item, flush=True)
    payload = {
        "config": vars(args),
        "gamma": gamma,
        "shape": [args.rows, args.n_features, x.size(1), args.n_target],
        "phase_abs_max": phase_abs_max,
        "cache_dtype": "bfloat16",
        "results": results,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
    }
    text = json.dumps(payload, indent=2, default=str)
    print(text, flush=True)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
