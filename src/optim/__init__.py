from .admm import SuperADMMOptimizer
from .superadmm_qp import SuperADMMConfig, SuperADMMResult, superadmm_box_qp


def make_optimizer(name="superadmm", **kwargs):
    kwargs.pop("box_mode", None)
    if name in ("admm", "superadmm"):
        return SuperADMMOptimizer(**kwargs)
    raise ValueError("Joker-v2 block subproblems use optim='superadmm' (alias 'admm')")


__all__ = ["SuperADMMConfig", "SuperADMMResult", "SuperADMMOptimizer", "make_optimizer", "superadmm_box_qp"]
