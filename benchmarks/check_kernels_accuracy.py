import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kernels.flash import FlashDotKernelBackend
from kernels.kernel import make_kernel
from static_config import DATA_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--msd", action="store_true")
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--d", type=int, default=90)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.msd:
        raw = np.load(Path(DATA_DIR) / "YP-MSD/msd_train.npz")["X"]
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        selected = (raw[: args.n] - mean) / (std + np.finfo(raw.dtype).eps)
        x_all = torch.from_numpy(selected).float().cuda()
        del raw, selected
    else:
        torch.manual_seed(42)
        x_all = torch.randn(args.n, args.d, device="cuda")
    x = x_all[: args.rows].contiguous()
    gamma = 1 / (2 * x_all.size(1))
    torch.manual_seed(43)
    values = torch.randn(args.n, 3, device="cuda")
    results = []
    for name, order in [("rbf", 0), ("matern", 0), ("student", 0), ("arccos", 0), ("arccos", 1), ("lap", 0)]:
        reference = make_kernel(name, gamma=gamma, order=order)
        golden = reference(x.double(), x_all.double()) @ values.double()
        variants = [("keops_fp32", None, None)] if name == "lap" else [
            ("bf16", torch.bfloat16, True),
            ("tf32", torch.float32, True),
            ("fp32", torch.float32, False),
        ]
        for label, dtype, tf32 in variants:
            if name == "lap":
                actual = reference.kernel_matvec(x, x_all, values)
            else:
                backend = FlashDotKernelBackend(
                    make_kernel(name, gamma=gamma, order=order),
                    device=x.device,
                    storage_dtype=dtype,
                    allow_tf32=tf32,
                    block_size=args.rows,
                    n_target=3,
                )
                actual = backend.kernel_matvec(x, x_all, values)
            error = actual.double() - golden
            rel = torch.linalg.vector_norm(error) / torch.linalg.vector_norm(golden).clamp_min(1e-300)
            item = {
                "kernel": name,
                "order": order,
                "variant": label,
                "rel_l2": rel.item(),
                "max_abs": error.abs().max().item(),
                "finite": bool(torch.isfinite(actual).all().item()),
            }
            results.append(item)
            print(item, flush=True)
            if name != "lap":
                del backend
            del actual
    payload = {"msd": args.msd, "n": args.n, "rows": args.rows, "gamma": gamma, "results": results}
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
