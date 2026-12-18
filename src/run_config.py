import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from criterion import make_criterion
from kernels.kernel import KernelBase, make_kernel
from static_config import DATA_DIR, MACHINE_NAME
from task.task import make_task


def _parse_incore(value):
    if value == "auto":
        return value
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("incore must be auto, true, or false")


class RuntimeConfig:
    def __init__(self, args=None):
        parser = argparse.ArgumentParser(description="Joker-v2")
        self.parser = parser
        self._add_arguments(parser)
        self.config = vars(parser.parse_args(args))
        self.config["device"] = torch.device(self.config["device"])
        self.config["dtype"] = (
            torch.float64 if self.config["dtype"] in ("float64", "double") else torch.float32
        )
        if self.config["max_iter_subprob"] is None:
            self.config["max_iter_subprob"] = 1
        KernelBase._use_keops = self.config["kernel_backend"] != "dense" and not self.config["no_keops"]
        self.eval_res = None

    def _add_arguments(self, p):
        p.add_argument("--dataset", default="msd", choices=["msd", "susy", "higgs", "houseelec", "cifar5m"])
        p.add_argument("--criterion", default="mse", choices=["mse", "huber", "svm", "log", "svr"])
        p.add_argument("--c", type=float, default=1.0)
        p.add_argument("--delta_huber", type=float, default=0.5)
        p.add_argument("--eps_insensitive", type=float, default=0.1)
        p.add_argument("--kernel", default="rbf", choices=["rbf", "lap", "student", "matern", "matern12", "matern0.5", "matern32", "arccos"])
        p.add_argument("--arc-order", type=int, default=0, choices=[0, 1])
        p.add_argument("--kernel-sig", type=float, default=-1)
        p.add_argument("--n_rff", type=int, default=-1)
        p.add_argument("--n_fastfood", type=int, default=-1)
        p.add_argument("--data_blksz", type=int, default=2048)
        p.add_argument("--eval_blksz", type=int, default=4096)
        p.add_argument("--blksz", type=int, default=2048)
        p.add_argument("--m-chunk", type=int, default=16384)
        p.add_argument("--psi-cache-cap-mib", type=int, default=1024)
        p.add_argument("--prefetch-mode", choices=["async", "sync"], default="async")
        p.add_argument("--prefetch-profile", action="store_true")
        p.add_argument("--rff-projection-precision", choices=["auto", "fp32", "tf32"], default="auto")
        p.add_argument("--blk_strategy", default="random", choices=["random", "cyclic"])
        p.add_argument("--max_iter", type=int, default=10000)
        p.add_argument("--max_iter_subprob", "--sub", type=int, default=None)
        p.add_argument("--optim", default="superadmm", choices=["superadmm", "admm"])
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--dtype", default="float32", choices=["float32", "float64", "double"])
        p.add_argument("--incore", nargs="?", const=True, default="auto", type=_parse_incore)
        p.add_argument("--no-incore", dest="incore", action="store_false")
        p.add_argument("--do_transform", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--do_target_transform", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--kernel-backend", default="auto", choices=["auto", "flash", "dense", "keops"])
        p.add_argument("--storage-dtype", default="bf16", choices=["bf16", "fp16", "tf32", "fp32"])
        p.add_argument("--allow_tf32", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--split-n", type=int, default=None)
        p.add_argument("--kernel-warps", type=int, default=4)
        p.add_argument("--kernel-stages", type=int, default=2)
        p.add_argument("--precision-schedule", default="bf16", choices=["bf16", "bf16_tf32", "bf16_fp32"])
        p.add_argument("--physical-shuffle", action=argparse.BooleanOptionalAction, default=None)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--admm_max_iter", "--admm_iter", type=int, default=60)
        p.add_argument("--alpha", type=float, default=8.0)
        p.add_argument("--stop-mode", default="eps_cert", choices=["eps_cert", "kkt"])
        p.add_argument("--eps-target", type=float, default=0.25)
        p.add_argument("--rbound", type=float, default=1e4)
        p.add_argument("--rho0", type=float, default=1.0)
        p.add_argument("--sigma", type=float, default=1e-6)
        p.add_argument("--guard", default="stagnation", choices=["stagnation", "none"])
        p.add_argument("--eps_abs", type=float, default=1e-8)
        p.add_argument("--eps_rel", type=float, default=0.0)
        p.add_argument("--kkt_tol", type=float, default=1e-6)
        p.add_argument("--cg_tol", type=float, default=0.25)
        p.add_argument("--cg_max_iter", type=int, default=10)
        p.add_argument("--cg-steps", type=int, default=10)
        p.add_argument("--window", type=int, default=4)
        p.add_argument("--use-graph", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--compile-pcg", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--collect-stats", action="store_true")
        p.add_argument("--admm_verbose", action="store_true")
        p.add_argument("--verbose_freq", type=int, default=5000)
        p.add_argument("--verbose_primal_dual", action="store_true")
        p.add_argument("--final-primal-dual", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--validate-during-fit", action="store_true")
        p.add_argument("--progress", action="store_true")
        p.add_argument("--sv_tol", type=float, default=None)
        p.add_argument("--max_trust_region_size", type=float, default=16, help=argparse.SUPPRESS)
        p.add_argument("--region_shrink_freq", type=int, default=1000, help=argparse.SUPPRESS)
        p.add_argument("--region_shrink_rate", type=float, default=0.5, help=argparse.SUPPRESS)
        p.add_argument("--box_mode", default="face", choices=["face", "stop"], help=argparse.SUPPRESS)
        p.add_argument("--no-keops", action="store_true")
        p.add_argument("--output", type=Path, default=None)
        p.add_argument("--csv", action="store_true")

    def get_task(self):
        return make_task(
            self.config["dataset"],
            do_transform=self.config["do_transform"],
            do_target_transform=self.config["do_target_transform"],
        )

    def get_criterion(self):
        return make_criterion(
            self.config["criterion"],
            c=self.config["c"],
            delta=self.config["delta_huber"],
            eps=self.config["eps_insensitive"],
            dtype=self.config["dtype"],
        )

    def get_kernel(self, gamma=1.0, d=2):
        if self.config["kernel_sig"] > 0:
            sigma = self.config["kernel_sig"]
            if self.config["kernel"] == "rbf":
                gamma = 0.5 / sigma**2
            elif self.config["kernel"] in ("lap", "matern", "matern12", "matern0.5"):
                gamma = 1 / sigma
        return make_kernel(
            self.config["kernel"], gamma=gamma, degree=d, order=self.config["arc_order"]
        )

    def model_kwargs(self):
        cfg = self.config
        keys = (
            "optim", "admm_max_iter", "alpha", "stop_mode", "eps_target",
            "rbound", "rho0", "sigma", "guard", "eps_abs", "eps_rel", "kkt_tol",
            "cg_tol", "cg_max_iter", "cg_steps", "window", "use_graph", "compile_pcg",
            "collect_stats", "admm_verbose", "sv_tol", "kernel_backend", "storage_dtype",
            "allow_tf32", "split_n", "kernel_warps", "kernel_stages", "precision_schedule",
            "physical_shuffle", "seed", "eval_blksz", "m_chunk", "psi_cache_cap_mib",
            "prefetch_mode", "prefetch_profile", "rff_projection_precision",
        )
        kwargs = {key: cfg[key] for key in keys if cfg.get(key) is not None}
        kwargs["stop_mode"] = cfg["stop_mode"]
        kwargs["eps_target"] = cfg["eps_target"]
        kwargs["use_graph"] = cfg["use_graph"]
        kwargs["compile_pcg"] = cfg["compile_pcg"]
        return kwargs

    def full_config(self):
        return self.config

    def collect_result(self, result):
        self.eval_res = result

    def summary(self, result):
        row = {**self.config, **result, "machine": MACHINE_NAME}
        frame = pd.DataFrame(row, index=[0])
        filename = Path("reports") / f"{self.config['dataset']}_run_summary_{MACHINE_NAME}.csv"
        filename.parent.mkdir(exist_ok=True)
        frame.to_csv(filename, mode="a", header=not filename.exists(), index=False)
        return frame
