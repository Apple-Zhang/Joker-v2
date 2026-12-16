import torch

from run_config import RuntimeConfig


def test_optimized_defaults_and_msd_flags():
    rc = RuntimeConfig(["--dataset", "msd", "--criterion", "huber", "--delta_huber", "0.5"])
    cfg = rc.full_config()
    assert cfg["blksz"] == 2048
    assert cfg["n_rff"] == -1
    assert cfg["compile_pcg"]
    assert rc.get_criterion().delta == 0.5
    assert rc.model_kwargs()["stop_mode"] == "eps_cert"
    assert rc.model_kwargs()["rbound"] == 1e4


def test_explicit_fp64_legacy_flags():
    rc = RuntimeConfig([
        "--dtype", "float64", "--kernel-backend", "dense", "--stop-mode", "kkt",
        "--rbound", "1e8", "--no-use-graph", "--no-compile-pcg",
    ])
    assert rc.full_config()["dtype"] == torch.float64
    kwargs = rc.model_kwargs()
    assert kwargs["stop_mode"] == "kkt"
    assert kwargs["rbound"] == 1e8
    assert not kwargs["use_graph"]
    assert not kwargs["compile_pcg"]


def test_arccos_cli_order():
    rc = RuntimeConfig(["--kernel", "arccos", "--arc-order", "1"])
    assert rc.get_kernel().order == 1
