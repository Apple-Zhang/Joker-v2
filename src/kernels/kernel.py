import sys
import torch
import torch.nn.functional as F
from .fastfood import Fastfood
from typing import Callable

if sys.platform == "win32":
    class _FakeFcntl:
        LOCK_EX = 2; LOCK_NB = 4; LOCK_UN = 8
        @staticmethod
        def flock(*a, **kw): pass
    sys.modules.setdefault("fcntl", _FakeFcntl())

def _get_d2_matrix(x: torch.Tensor, y: torch.Tensor):
    # Compute the pairwise distance matrix
    d2x = (x*x).sum(dim=1)
    d2y = (y*y).sum(dim=1)
    d2 = d2x.unsqueeze_(1) + d2y.unsqueeze_(0)
    d2.addmm_(x, y.t(), beta=1, alpha=-2)
    d2.clamp_min_(0)
    return d2

def _gaussian(x: torch.Tensor, y: torch.Tensor, gamma: float):
    d2 = _get_d2_matrix(x, y)
    d2 *= -gamma
    d2.exp_()
    return d2

def _tstudent(x: torch.Tensor, y: torch.Tensor, gamma: float):
    d2 = _get_d2_matrix(x, y)
    d2 *= gamma
    d2.add_(1)
    d2.reciprocal_()
    return d2

class KernelMatvecOperator:
    """Wrapper around kernel_matvec that supports @ for fused K @ v products."""
    def __init__(self, kernel_matvec_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
                 x: torch.Tensor, kernel: "KernelBase" = None):
        self._matvec = kernel_matvec_fn
        self.x = x
        self.kernel = kernel

    def __matmul__(self, v: torch.Tensor) -> torch.Tensor:
        return self._matvec(self.x, self.x, v)

    def dense_bytes(self) -> int:
        n = self.x.size(0)
        return n * n * self.x.element_size()

    def dense(self) -> torch.Tensor:
        """Materialize K(x, x) with the dense pairwise kernel, not KeOps @ I."""
        if self.kernel is not None:
            return self.kernel(self.x, self.x)
        eye = torch.eye(self.x.size(0), dtype=self.x.dtype, device=self.x.device)
        return self._matvec(self.x, self.x, eye)


class KernelBase:
    _use_keops = True
    _keops_checked = False
    _keops_available = False

    def __init__(self, kernel="rbf"):
        self.name = kernel
        self.apply_inexact_map = None

    @staticmethod
    def _check_keops():
        if not KernelBase._keops_checked:
            try:
                from pykeops.torch import LazyTensor, Vi, Vj, Pm
                KernelBase._keops_available = True
            except Exception:
                KernelBase._keops_available = False
            KernelBase._keops_checked = True
        return KernelBase._keops_available

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Kernel not implemented")

    def init_inexact(self, dim: int, n_features: int, device="cuda:0", inexact_type="rff", dtype=torch.float32):
        raise NotImplementedError("Inexact model not implemented for this kernel yet")

    def kernel_matvec(self, x_i: torch.Tensor, x_j: torch.Tensor, v_j: torch.Tensor) -> torch.Tensor:
        """Fused K(x_i, x_j) @ v_j.  KeOps LazyTensor > PyTorch fused > dense fallback."""
        x_i = x_i.contiguous().to(device=x_i.device, dtype=x_i.dtype)
        x_j = x_j.contiguous().to(device=x_i.device, dtype=x_i.dtype)
        v_j = v_j.contiguous().to(device=x_i.device, dtype=x_i.dtype)
        if KernelBase._use_keops and self._check_keops():
            try:
                return self._keops_vec_impl(x_i, x_j, v_j)
            except Exception:
                pass
        if KernelBase._use_keops:
            try:
                return self._fused_matvec_impl(x_i, x_j, v_j)
            except Exception:
                pass
        return self(x_i, x_j) @ v_j

    def _keops_vec_impl(self, x_i: torch.Tensor, x_j: torch.Tensor, v_j: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(f"KeOps not implemented for {self.name}")

    def _fused_matvec_impl(self, x_i: torch.Tensor, x_j: torch.Tensor, v_j: torch.Tensor) -> torch.Tensor:
        return self(x_i, x_j) @ v_j

    def __repr__(self) -> str:
        return f"Kernel({self.name})"

    def __str__(self) -> str:
        return f"Kernel({self.name})"
    
class KeRBF(KernelBase):
    def __init__(self, gamma=1.0):
        super().__init__("rbf")
        self.gamma = gamma

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        return _gaussian(x, y, self.gamma)

    def _keops_vec_impl(self, x_i, x_j, v_j):
        from pykeops.torch import LazyTensor, Vi, Vj, Pm
        D, C = x_i.shape[1], v_j.shape[1]
        xi = Vi(0, D); yj = Vj(1, D); pj = Vj(2, C); g = Pm(3, 1)
        d2 = ((xi - yj) ** 2).sum()
        K = (-g * d2).exp()
        result = (K * pj).sum_reduction(axis=1)
        return result(x_i, x_j, v_j,
                      torch.tensor([self.gamma], device=x_i.device, dtype=x_i.dtype))

    def _fused_matvec_impl(self, x_i, x_j, v_j):
        d2 = (x_i * x_i).sum(dim=1, keepdim=True) + (x_j * x_j).sum(dim=1) - 2 * x_i @ x_j.t()
        d2.clamp_min_(0)
        K = (-self.gamma * d2).exp_()
        return K @ v_j

    def init_inexact(self, dim, n_features, inexact_type="rff", device="cuda:0", dtype=torch.float32):
        if inexact_type == "rff":
            self.W = torch.randn(dim, n_features, device=device, dtype=dtype) * ((2.0 * self.gamma) ** 0.5)
            self.b = torch.rand(n_features, device=device, dtype=dtype) * (2 * 3.14159265358979323846)
            self.apply_inexact_map = lambda x: torch.cos(torch.mm(x, self.W) + self.b) * ((2.0 / n_features) ** 0.5)
        elif inexact_type == "fastfood":
            sig = (1 / (2*self.gamma)) ** 0.5
            self.fastfood = Fastfood(dim, n_features // dim, sig, device=device, dtype=torch.float32)
            self.apply_inexact_map = self.fastfood.apply_feature_map
            print("Warning: Fastfood is experimental and may not work as expected")
        else:
            raise ValueError(f"Unsupported inexact type: {inexact_type}")

    def __repr__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"
    def __str__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"


class KeLinear(KernelBase):
    def __init__(self):
        super().__init__("linear")

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        return x @ y.t()
    
    def init_inexact(self, dim: int, n_features: int, device="cuda:0", dtype=torch.float64):
        self.apply_inexact_map: Callable[[torch.Tensor], torch.Tensor] = lambda x: x
    
    def __repr__(self) -> str:
        return f"Kernel({self.name})"
    
    def __str__(self) -> str:
        return f"Kernel({self.name})"
    
class KePoly(KernelBase):
    def __init__(self, degree=2):
        super().__init__("poly")
        self.degree = degree

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        return (x @ y.t() + 1) ** self.degree
    
    def __repr__(self) -> str:
        return f"Kernel({self.name}, degree={self.degree})"
    
    def __str__(self) -> str:
        return f"Kernel({self.name}, degree={self.degree})"
    
class KeSigmoid(KernelBase):
    def __init__(self, alpha=1.0, beta=0.0):
        super().__init__("sigmoid")
        self.alpha = alpha
        self.beta = beta

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        return torch.tanh(self.alpha * x @ y.t() + self.beta)
    
    def __repr__(self) -> str:
        return f"Kernel({self.name}, alpha={self.alpha}, beta={self.beta})"
    
    def __str__(self) -> str:
        return f"Kernel({self.name}, alpha={self.alpha}, beta={self.beta})"
    
class KeStudenT(KernelBase):
    def __init__(self, gamma=1.0):
        super().__init__("Student-T")
        self.gamma = gamma

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        return _tstudent(x, y, self.gamma)

    def _keops_vec_impl(self, x_i, x_j, v_j):
        from pykeops.torch import LazyTensor, Vi, Vj, Pm
        D, C = x_i.shape[1], v_j.shape[1]
        xi = Vi(0, D); yj = Vj(1, D); pj = Vj(2, C); g = Pm(3, 1)
        d2 = ((xi - yj) ** 2).sum()
        K = 1.0 / (g * d2 + 1.0)
        result = (K * pj).sum_reduction(axis=1)
        return result(x_i, x_j, v_j,
                      torch.tensor([self.gamma], device=x_i.device, dtype=x_i.dtype))

    def _fused_matvec_impl(self, x_i, x_j, v_j):
        d2 = (x_i * x_i).sum(dim=1, keepdim=True) + (x_j * x_j).sum(dim=1) - 2 * x_i @ x_j.t()
        d2.clamp_min_(0)
        d2 *= self.gamma
        d2 += 1
        K = d2.reciprocal_()
        return K @ v_j

    def __repr__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"
    def __str__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"

class KeLaplace(KernelBase):
    def __init__(self, gamma=1.0):
        super().__init__("lap")
        self.gamma = gamma

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        gram = torch.cdist(x, y, p=1)
        gram *= -self.gamma
        gram.exp_()
        return gram

    def _keops_vec_impl(self, x_i, x_j, v_j):
        from pykeops.torch import LazyTensor, Vi, Vj, Pm
        D, C = x_i.shape[1], v_j.shape[1]
        xi = Vi(0, D); yj = Vj(1, D); pj = Vj(2, C); g = Pm(3, 1)
        r = (xi - yj).abs().sum()
        K = (-g * r).exp()
        result = (K * pj).sum_reduction(axis=1)
        return result(x_i, x_j, v_j,
                      torch.tensor([self.gamma], device=x_i.device, dtype=x_i.dtype))

    def _fused_matvec_impl(self, x_i, x_j, v_j):
        d = torch.cdist(x_i, x_j, p=1)
        K = (-self.gamma * d).exp_()
        return K @ v_j

    def init_inexact(self, dim: int, n_features: int, device="cuda:0", inexact_type="rff", dtype=torch.float64):
        if inexact_type == "rff":
            cauchy = torch.distributions.cauchy.Cauchy(0, self.gamma)
            W = cauchy.sample((dim, n_features)).to(device=device, dtype=dtype)
            b = torch.rand(n_features, device=device, dtype=dtype) * (2 * 3.14159265358979323846)
            self.apply_inexact_map: Callable[[torch.Tensor], torch.Tensor] = \
                                    lambda x: torch.cos(torch.mm(x, W) + b) * ((2.0 / n_features) ** 0.5)
        elif inexact_type == "fastfood":
            raise NotImplementedError("Fastfood not implemented for Laplace kernel")
        else:
            raise ValueError(f"Unsupported inexact type: {inexact_type}")
    
    def __repr__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"
    
    def __str__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"


class KeMatern12(KernelBase):
    """Matérn-ν=1/2 (exponential / OU): k(r) = exp(-γ r), r = ||x-y||_2.

    γ = 1/ℓ.  This is NOT Joker's `lap` kernel: `lap` uses L1,
    exp(-γ ||x-y||_1).  ν=3/2 is KeMatern32; ν=∞ is RBF.
    """

    def __init__(self, gamma=1.0):
        super().__init__("matern12")
        self.gamma = gamma

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        d2 = _get_d2_matrix(x, y)
        r = d2.clamp_min_(0).sqrt_()
        return (-self.gamma * r).exp()

    def _keops_vec_impl(self, x_i, x_j, v_j):
        from pykeops.torch import Vi, Vj, Pm
        D, C = x_i.shape[1], v_j.shape[1]
        xi = Vi(0, D); yj = Vj(1, D); pj = Vj(2, C); g = Pm(3, 1)
        r = ((xi - yj) ** 2).sum().sqrt()
        K = (-g * r).exp()
        result = (K * pj).sum_reduction(axis=1)
        return result(x_i, x_j, v_j,
                      torch.tensor([self.gamma], device=x_i.device, dtype=x_i.dtype))

    def _fused_matvec_impl(self, x_i, x_j, v_j):
        d2 = (x_i * x_i).sum(dim=1, keepdim=True) + (x_j * x_j).sum(dim=1) - 2 * x_i @ x_j.t()
        r = d2.clamp_min_(0).sqrt_()
        K = (-self.gamma * r).exp_()
        return K @ v_j

    def __repr__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"

    def __str__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"


class KeMatern32(KernelBase):
    """Matérn-ν=3/2: k(r) = (1 + γ r) exp(-γ r), r = ||x-y||_2.

    γ = √3 / ℓ.  Once-differentiable; sits between Matérn-1/2 and RBF.
    """

    def __init__(self, gamma=1.0):
        super().__init__("matern32")
        self.gamma = gamma

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        d2 = _get_d2_matrix(x, y)
        r = d2.clamp_min_(0).sqrt_()
        gr = r * self.gamma
        return (gr + 1) * (-gr).exp()

    def _keops_vec_impl(self, x_i, x_j, v_j):
        from pykeops.torch import Vi, Vj, Pm
        D, C = x_i.shape[1], v_j.shape[1]
        xi = Vi(0, D); yj = Vj(1, D); pj = Vj(2, C); g = Pm(3, 1)
        r = ((xi - yj) ** 2).sum().sqrt()
        K = (1 + g * r) * (-g * r).exp()
        result = (K * pj).sum_reduction(axis=1)
        return result(x_i, x_j, v_j,
                      torch.tensor([self.gamma], device=x_i.device, dtype=x_i.dtype))

    def _fused_matvec_impl(self, x_i, x_j, v_j):
        d2 = (x_i * x_i).sum(dim=1, keepdim=True) + (x_j * x_j).sum(dim=1) - 2 * x_i @ x_j.t()
        r = d2.clamp_min_(0).sqrt_()
        gr = r * self.gamma
        K = (gr + 1) * (-gr).exp_()
        return K @ v_j

    def __repr__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"

    def __str__(self) -> str:
        return f"Kernel({self.name}, gamma={self.gamma})"


class KeArcCos(KernelBase):
    def __init__(self, order=0):
        if order not in (0, 1):
            raise ValueError("ArcCos supports order 0 or 1")
        super().__init__(f"arccos{order}")
        self.order = order

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        norm_x = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        norm_y = torch.linalg.vector_norm(y, dim=1, keepdim=True)
        valid = (norm_x > 0) & (norm_y.T > 0)
        inv_x = torch.where(norm_x > 0, norm_x.reciprocal(), torch.zeros_like(norm_x))
        inv_y = torch.where(norm_y > 0, norm_y.reciprocal(), torch.zeros_like(norm_y))
        cos_theta = ((x @ y.T) * inv_x * inv_y.T).clamp_(-1.0, 1.0)
        theta = torch.acos(cos_theta)
        if self.order == 0:
            return torch.where(valid, 1.0 - theta / torch.pi, torch.zeros_like(theta))
        sin_theta = (1.0 - cos_theta.square()).clamp_min_(0).sqrt_()
        value = norm_x * norm_y.T * (sin_theta + (torch.pi - theta) * cos_theta) / torch.pi
        return torch.where(valid, value, torch.zeros_like(value))

    def __repr__(self):
        return f"Kernel({self.name})"

    __str__ = __repr__


KeStudentT = KeStudenT


def make_kernel(kernel: str, **kwargs):
    gamma = float(kwargs.get("gamma", 1.0))
    if kernel == "rbf":
        return KeRBF(gamma)
    elif kernel == "lap":
        return KeLaplace(gamma)
    elif kernel in ("matern", "matern12", "matern0.5", "exp"):
        return KeMatern12(gamma)
    elif kernel in ("matern32", "matern1.5"):
        return KeMatern32(gamma)
    elif kernel == "linear":
        return KeLinear()
    elif kernel == "poly":
        return KePoly(kwargs.get("degree", kwargs.get("d", 2)))
    elif kernel == "sigmoid":
        return KeSigmoid(gamma)
    elif kernel == "student":
        return KeStudenT(gamma)
    elif kernel in ("arccos", "arc_cos", "arc"):
        return KeArcCos(int(kwargs.get("order", 0)))
    else:
        raise ValueError(f"Unknown kernel: {kernel}")