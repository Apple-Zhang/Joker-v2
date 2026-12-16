from abc import ABC, abstractmethod
from math import log

import torch
import torch.nn.functional as F


class DualCriterion(ABC):
    dual_is_quadratic = False
    box_kind = "general"

    def __init__(self, c: float = 1.0):
        self.c = c
        self.task_type = None
        self.mu_low = None

    @abstractmethod
    def __call__(self, alpha: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def grad(self, alpha: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def hess(self, alpha: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def primal_obj(self, y_pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def box(self, y: torch.Tensor):
        pass

    def name(self):
        return self.__class__.__name__

    def __str__(self):
        return f"{self.__class__.__name__}(c={self.c})"

    __repr__ = __str__


class LogLoss(DualCriterion):
    box_kind = "finite"

    def __init__(self, c: float = 1.0, dtype: torch.dtype = torch.float64):
        super().__init__(c)
        self.task_type = "classification"
        self.c_eps = torch.nextafter(
            torch.tensor(c, dtype=dtype), torch.tensor(0.0, dtype=dtype)
        ).item()
        self.eps = c - self.c_eps
        self.box_lower = self.eps
        self.box_upper = self.c_eps
        self.max_hess = (1 / self.eps) ** 0.5
        self.mu_low = 4 / c
        self.const = -c * log(c)

    def __call__(self, alpha, y):
        alpha_y = alpha * y
        return (alpha_y * alpha_y.log()).sum(dim=0) + (
            (self.c - alpha_y) * (self.c - alpha_y).log()
        ).sum(dim=0) - self.const * y.size(0)

    def grad(self, alpha, y):
        alpha_y = alpha * y
        return y * (alpha_y / (self.c - alpha_y)).log()

    def hess(self, alpha, y):
        alpha_y = alpha * y
        hess = self.c / (alpha_y * (self.c - alpha_y))
        return hess.clamp(max=self.max_hess)

    def primal_obj(self, y_pred, y):
        return F.softplus(-y_pred * y).sum() * self.c

    def box(self, y):
        mask_pos = y > 0
        lower = self.box_lower * torch.ones_like(y)
        upper = self.box_upper * torch.ones_like(y)
        lower[~mask_pos] = -self.box_upper
        upper[~mask_pos] = -self.box_lower
        return lower, upper

    def __str__(self):
        return f"LogLoss(c={self.c}, eps={self.eps}, max_hess={self.max_hess})"

    __repr__ = __str__


class SquaredHinge(DualCriterion):
    dual_is_quadratic = True
    box_kind = "semi_infinite"

    def __init__(self, c: float = 1.0):
        super().__init__(c)
        self.task_type = "classification"
        self.box_lower = 0
        self.box_upper = float("inf")
        self.mu_low = 1 / c

    def __call__(self, alpha, y):
        return 0.5 * (alpha * alpha).sum(dim=0) / self.c - (alpha * y).sum(dim=0)

    def grad(self, alpha, y):
        return alpha / self.c - y

    def hess(self, alpha, y):
        return torch.ones_like(alpha) / self.c

    def primal_obj(self, y_pred, y):
        return 0.5 * F.relu(1 - y_pred * y).pow(2).sum() * self.c

    def box(self, y):
        lower = -torch.inf * torch.ones_like(y)
        upper = torch.inf * torch.ones_like(y)
        mask_pos = y > 0
        lower[mask_pos] = 0
        upper[~mask_pos] = 0
        return lower, upper


class MeanSquareError(SquaredHinge):
    box_kind = "unconstrained"

    def __init__(self, c: float = 1.0):
        super().__init__(c)
        self.task_type = "regression"
        self.box_lower = -float("inf")
        self.box_upper = float("inf")

    def primal_obj(self, y_pred, y):
        return 0.5 * (y_pred - y).pow(2).sum() * self.c

    def box(self, y):
        return self.box_lower * torch.ones_like(y), self.box_upper * torch.ones_like(y)


class Huber(SquaredHinge):
    box_kind = "finite"

    def __init__(self, c: float = 1.0, delta: float = 0.5):
        super().__init__(c)
        self.task_type = "regression"
        self.box_lower = -c * delta
        self.box_upper = c * delta
        self.delta = delta

    def primal_obj(self, y_pred, y):
        return F.huber_loss(y_pred, y, delta=self.delta, reduction="sum") * self.c

    def box(self, y):
        return self.box_lower * torch.ones_like(y), self.box_upper * torch.ones_like(y)

    def __str__(self):
        return f"Huber(c={self.c}, delta={self.delta})"

    __repr__ = __str__


class EpsInsensitive(DualCriterion):
    box_kind = "finite"

    def __init__(self, c: float = 1.0, eps: float = 0.1):
        super().__init__(c)
        self.task_type = "regression"
        self.box_lower = -c
        self.box_upper = c
        self.eps = eps

    def __call__(self, alpha, y):
        return alpha.abs().sum(dim=0) * self.eps - (alpha * y).sum(dim=0)

    def grad(self, alpha, y):
        return alpha.sign() * self.eps - y

    def hess(self, alpha, y):
        return torch.zeros_like(alpha)

    def primal_obj(self, y_pred, y):
        loss = ((y_pred - y).abs() - self.eps).clamp(min=0)
        return loss.sum() * self.c

    def box(self, y):
        return self.box_lower * torch.ones_like(y), self.box_upper * torch.ones_like(y)
