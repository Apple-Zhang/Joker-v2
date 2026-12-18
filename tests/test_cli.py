import torch

from optim import make_optimizer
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


def test_out_of_core_and_rff_flags():
    assert RuntimeConfig([]).full_config()["incore"] == "auto"
    assert not RuntimeConfig(["--no-incore"]).full_config()["incore"]
    assert RuntimeConfig(["--incore"]).full_config()["incore"]
    rc = RuntimeConfig([
        "--incore", "auto", "--prefetch-mode", "sync", "--m-chunk", "8192",
        "--eval_blksz", "1024", "--rff-projection-precision", "fp32",
    ])
    kwargs = rc.model_kwargs()
    assert kwargs["prefetch_mode"] == "sync"
    assert kwargs["m_chunk"] == 8192
    assert kwargs["eval_blksz"] == 1024
    assert kwargs["rff_projection_precision"] == "fp32"


def test_legacy_trust_region_flags_are_accepted_but_not_forwarded():
    rc = RuntimeConfig([
        "--max_trust_region_size", "32", "--region_shrink_freq", "500",
        "--region_shrink_rate", "0.25", "--box_mode", "stop",
    ])
    cfg = rc.full_config()
    assert cfg["max_trust_region_size"] == 32
    assert cfg["region_shrink_freq"] == 500
    assert cfg["region_shrink_rate"] == 0.25
    assert cfg["box_mode"] == "stop"
    assert "box_mode" not in rc.model_kwargs()
    optimizer = make_optimizer(box_mode=cfg["box_mode"])
    assert not hasattr(optimizer.admm_config, "box_mode")
    help_text = rc.parser.format_help()
    for option in (
        "--max_trust_region_size", "--region_shrink_freq",
        "--region_shrink_rate", "--box_mode",
    ):
        assert option not in help_text
