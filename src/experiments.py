import json
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from joker import InexactJoker, Joker
from run_config import RuntimeConfig


def _json_value(value):
    if isinstance(value, (torch.dtype, torch.device, Path)):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def main():
    data_start = time.perf_counter()
    run_config = RuntimeConfig()
    cfg = run_config.full_config()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    task = run_config.get_task()
    X_train, y_train, X_test, y_test = task.load_data()
    pairwise = torch.pdist(X_train[:10000])
    sig2 = pairwise.square_().mean()
    del pairwise
    data_prep_s = time.perf_counter() - data_start
    data_prep_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    print(
        f"data train={tuple(X_train.shape)} test={tuple(X_test.shape)} "
        f"gamma={1 / sig2.item():.9g} prep_s={data_prep_s:.3f}",
        flush=True,
    )
    criterion = run_config.get_criterion()
    kernel = run_config.get_kernel(gamma=1 / sig2, d=X_train.size(1))
    model_kw = run_config.model_kwargs()
    if cfg["device"].type == "cuda":
        torch.cuda.set_device(cfg["device"])
        torch.cuda.reset_peak_memory_stats(cfg["device"])
    total_start = time.perf_counter()
    init_start = total_start
    common = dict(
        dtype=cfg["dtype"],
        kernel=kernel,
        criterion=criterion,
        device=cfg["device"],
        opt_blksz=cfg["blksz"],
        data_blksz=cfg["data_blksz"],
        incore=cfg["incore"],
        **model_kw,
    )
    if cfg["n_rff"] > 0:
        model = InexactJoker(
            X_train, y_train, n_features=cfg["n_rff"], feature_type="rff", **common
        )
    elif cfg["n_fastfood"] > 0:
        model = InexactJoker(
            X_train, y_train, n_features=cfg["n_fastfood"], feature_type="fastfood", **common
        )
    else:
        model = Joker(X_train, y_train, **common)
    if cfg["device"].type == "cuda":
        torch.cuda.synchronize(cfg["device"])
    init_s = time.perf_counter() - init_start
    fit_start = time.perf_counter()
    model.fit(
        max_iter=cfg["max_iter"],
        max_iter_subprob=cfg["max_iter_subprob"],
        max_region_size=cfg["max_trust_region_size"],
        verbose_freq=cfg["verbose_freq"],
        region_shrink_freq=cfg["region_shrink_freq"],
        region_shrink_rate=cfg["region_shrink_rate"],
        blk_strategy=cfg["blk_strategy"],
        val_x=X_test if cfg["validate_during_fit"] else None,
        val_y=y_test if cfg["validate_during_fit"] else None,
        metric=task.metric if cfg["validate_during_fit"] else None,
        verbose_primal_dual=cfg["verbose_primal_dual"],
        progress=cfg["progress"],
    )
    fit_wall_s = time.perf_counter() - fit_start
    eval_start = time.perf_counter()
    prediction = model.predict(X_test, y_test)
    eval_res = {key: float(value) for key, value in task.metric(prediction).items()}
    if cfg["final_primal_dual"]:
        primal, dual = model.eval_primal_dual()
        eval_res.update(primal_objective=primal, dual_objective=dual, dual_gap=primal - dual)
    lower, upper = criterion.box(model.y.to(device=model.device, dtype=model.dtype))
    violation = torch.maximum(lower - model.alpha, model.alpha - upper).clamp_min(0).max()
    eval_res["box_violation"] = float(violation.item())
    eval_res["alpha_finite"] = bool(torch.isfinite(model.alpha).all().item())
    eval_res["n_sv"] = int(model.n_sv)
    if cfg["device"].type == "cuda":
        torch.cuda.synchronize(cfg["device"])
    prediction_eval_s = time.perf_counter() - eval_start
    total_s = time.perf_counter() - total_start
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"
    result = {
        **eval_res,
        "total_s": total_s,
        "init_s": init_s,
        "fit_wall_s": fit_wall_s,
        "fit_internal_s": model.fit_time,
        "prediction_eval_s": prediction_eval_s,
        "data_prep_s": data_prep_s,
        "data_prep_peak_rss_bytes": data_prep_peak_rss,
        "data_prep_timing": getattr(task, "prep_timing", None),
        "incore_actual": getattr(model, "incore", True),
        "rff_projection_precision_actual": getattr(
            getattr(model, "rff_backend", None), "projection_precision", None
        ),
        "rff_cache_enabled": getattr(getattr(model, "rff_backend", None), "cache_enabled", None),
        "prefetch_stats": getattr(model, "prefetch_stats", None),
        "ms_per_outer": 1000 * fit_wall_s / cfg["max_iter"],
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(cfg["device"]) if cfg["device"].type == "cuda" else 0,
        "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(cfg["device"]) if cfg["device"].type == "cuda" else 0,
        "gamma": float(1 / sig2),
        "device_name": torch.cuda.get_device_name(cfg["device"]) if cfg["device"].type == "cuda" else "cpu",
        "sm_count": torch.cuda.get_device_properties(cfg["device"]).multi_processor_count if cfg["device"].type == "cuda" else 0,
        "torch_version": torch.__version__,
        "commit": commit,
        "command": " ".join(sys.argv),
        "config": _json_value(cfg),
        "fit_history": model.fit_history,
    }
    text = json.dumps(_json_value(result), indent=2)
    print(text, flush=True)
    if cfg["output"]:
        cfg["output"].parent.mkdir(parents=True, exist_ok=True)
        cfg["output"].write_text(text + "\n")
    run_config.collect_result(result)
    if cfg["csv"]:
        run_config.summary(result)


if __name__ == "__main__":
    main()
