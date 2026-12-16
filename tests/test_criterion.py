import torch

from criterion import Huber, MeanSquareError, SquaredHinge, make_criterion
from criterion.collections import LogLoss


def test_quadratic_dual_metadata_matches_hessian_and_boxes():
    y = torch.tensor([1.0, -1.0])
    for criterion, kind in (
        (MeanSquareError(2.0), "unconstrained"),
        (Huber(2.0, 0.5), "finite"),
        (SquaredHinge(2.0), "semi_infinite"),
    ):
        assert criterion.dual_is_quadratic
        assert criterion.box_kind == kind
        assert criterion.mu_low == 0.5
        alpha = torch.zeros_like(y)
        assert (criterion.hess(alpha, y) == 0.5).all()
    assert not LogLoss(1.0).dual_is_quadratic


def test_huber_factory_accepts_cli_name_and_default():
    assert make_criterion("huber", c=1, delta_huber=0.25).delta == 0.25
    assert make_criterion("huber", c=1, delta_huber=-1).delta == 0.5
