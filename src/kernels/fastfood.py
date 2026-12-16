import numpy as np
import torch
from scipy.special import gammaincinv

try:
    from fast_hadamard_transform import hadamard_transform
except ImportError:
    hadamard_transform = None


def _fwht_torch(x: torch.Tensor) -> torch.Tensor:
    n = x.size(-1)
    if n < 1 or n & (n - 1):
        raise ValueError("Fastfood input dimension must be a power of two")
    y = x.clone()
    h = 1
    while h < n:
        z = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = z[..., 0, :].clone()
        b = z[..., 1, :].clone()
        z[..., 0, :] = a + b
        z[..., 1, :] = a - b
        h *= 2
    return y


class Fastfood:
    def __init__(self, input_dim, dim_multiplier, sigma, transform_type="fft", device="cpu", dtype=torch.float64):
        self.input_dim = input_dim
        self.output_dim = input_dim * dim_multiplier
        self.dim_multiplier = dim_multiplier
        self.sigma = sigma
        self.dtype = dtype
        self.device = torch.device(device)
        self.B = (torch.rand(self.output_dim, device=device, dtype=dtype) * 2 - 1).sign()
        self.P = [torch.randperm(input_dim, device=device) for _ in range(dim_multiplier)]
        self.G = torch.randn(self.output_dim, device=device, dtype=dtype)
        chi = gammaincinv(input_dim / 2, np.random.rand(self.output_dim))
        chi = np.sqrt(chi * 2)
        for i in range(dim_multiplier):
            start = i * input_dim
            end = start + input_dim
            norm = np.linalg.norm(self.G[start:end].detach().cpu().numpy())
            chi[start:end] /= max(norm, 1e-30)
        self.S = torch.from_numpy(chi).to(device=device, dtype=dtype)
        self.phase = torch.rand(self.output_dim, device=device, dtype=dtype) * (2 * np.pi)

    def _fwht(self, x):
        if hadamard_transform is not None and x.is_cuda:
            return hadamard_transform(x, scale=1.0)
        return _fwht_torch(x)

    def do_fastfood(self, x):
        x = x.to(device=self.device, dtype=torch.float32)
        res = torch.empty(x.size(0), self.output_dim, device=x.device, dtype=torch.float32)
        for i in range(self.dim_multiplier):
            start = i * self.input_dim
            end = start + self.input_dim
            z = x * self.B[start:end]
            z = self._fwht(z)
            z = z[:, self.P[i]]
            z = z * self.G[start:end]
            z = self._fwht(z)
            z = z * self.S[start:end]
            res[:, start:end] = z
        return res.to(self.dtype) / (self.sigma * np.sqrt(self.output_dim))

    def apply_feature_map(self, x):
        z = self.do_fastfood(x)
        return torch.cos(z + self.phase) * np.sqrt(2.0 / self.output_dim)
