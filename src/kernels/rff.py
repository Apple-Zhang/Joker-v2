import math

import torch

from .kernel import KeLaplace, KeRBF


class ChunkedRFFBackend:
    def __init__(
        self,
        kernel,
        dim,
        n_features,
        block_size,
        n_target,
        device="cuda:0",
        m_chunk=16384,
        cache_cap_bytes=1 << 30,
        workspace_rows=None,
        projection_precision="auto",
        allow_tf32=True,
    ):
        if not isinstance(kernel, (KeRBF, KeLaplace)):
            raise TypeError("Chunked RFF supports RBF and Laplace kernels")
        self.device = torch.device(device)
        self.n_features = int(n_features)
        self.block_size = int(block_size)
        self.workspace_rows = int(workspace_rows or block_size)
        self.n_target = int(n_target)
        self.m_chunk = min(int(m_chunk), self.n_features)
        if self.m_chunk < 1:
            raise ValueError("m_chunk must be positive")
        kernel.init_inexact(dim, self.n_features, inexact_type="rff", device=self.device, dtype=torch.float32)
        self.weight = kernel.W.T.contiguous()
        self.bias = kernel.b.contiguous()
        kernel.W = None
        kernel.b = self.bias
        kernel.apply_inexact_map = self.map
        self.scale = math.sqrt(2.0 / self.n_features)
        if projection_precision == "auto":
            self.projection_tf32 = isinstance(kernel, KeRBF) and allow_tf32
        elif projection_precision == "tf32":
            self.projection_tf32 = True
        elif projection_precision == "fp32":
            self.projection_tf32 = False
        else:
            raise ValueError(f"Unknown RFF projection precision: {projection_precision}")
        self.projection_precision = "tf32" if self.projection_tf32 else "fp32"
        cache_bytes = self.block_size * self.n_features * 2
        self.cache_enabled = cache_bytes <= int(cache_cap_bytes)
        self.psi_cache = (
            torch.empty(
                (self.block_size, self.n_features),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.cache_enabled
            else None
        )
        self.phase = torch.empty(
            (self.workspace_rows, self.m_chunk), dtype=torch.float32, device=self.device
        )
        self.cross = torch.empty(
            (self.workspace_rows, self.n_target), dtype=torch.float32, device=self.device
        )
        self.cross_part = torch.empty_like(self.cross)
        self.gram = torch.empty(
            (self.block_size, self.block_size), dtype=torch.float32, device=self.device
        )
        self.gram_part = torch.empty_like(self.gram)
        self.psi_fallback = (
            None
            if self.cache_enabled
            else torch.empty(
                (self.block_size, self.m_chunk), dtype=torch.bfloat16, device=self.device
            )
        )
        self._cache_rows = 0

    def _project_chunk(self, x, start, end):
        rows = x.size(0)
        width = end - start
        phase = self.phase[:rows, :width]
        torch.mm(x, self.weight[start:end].T, out=phase)
        phase.add_(self.bias[start:end]).cos_().mul_(self.scale)
        return phase

    def _gram_accumulate(self, psi_mm, gram, gram_part):
        torch.mm(psi_mm, psi_mm.T, out_dtype=torch.float32, out=gram_part)
        gram.add_(gram_part)

    def forward_train(self, x, theta):
        rows = x.size(0)
        if rows > self.block_size or theta.size(1) != self.n_target:
            raise ValueError("Training block exceeds the configured RFF buffers")
        gram = self.gram[:rows, :rows]
        gram_part = self.gram_part[:rows, :rows]
        cross = self.cross[:rows]
        cross_part = self.cross_part[:rows]
        gram.zero_()
        cross.zero_()
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.projection_tf32
        try:
            for start in range(0, self.n_features, self.m_chunk):
                end = min(start + self.m_chunk, self.n_features)
                phase = self._project_chunk(x, start, end)
                if self.cache_enabled:
                    psi_mm = self.psi_cache[:rows, start:end]
                    psi_mm.copy_(phase)
                else:
                    psi_mm = self.psi_fallback[:rows, : end - start]
                    psi_mm.copy_(phase)
                self._gram_accumulate(psi_mm, gram, gram_part)
                torch.mm(phase, theta[start:end], out=cross_part)
                cross.add_(cross_part)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        self._cache_rows = rows if self.cache_enabled else 0
        return gram, cross

    def forward(self, x, theta):
        rows = x.size(0)
        if rows > self.workspace_rows or theta.size(1) != self.n_target:
            raise ValueError("Evaluation block exceeds the configured RFF buffers")
        cross = self.cross[:rows]
        cross_part = self.cross_part[:rows]
        cross.zero_()
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.projection_tf32
        try:
            for start in range(0, self.n_features, self.m_chunk):
                end = min(start + self.m_chunk, self.n_features)
                phase = self._project_chunk(x, start, end)
                torch.mm(phase, theta[start:end], out=cross_part)
                cross.add_(cross_part)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        return cross

    def update_theta(self, theta, delta, x=None):
        rows = delta.size(0)
        use_cache = self.cache_enabled and self._cache_rows == rows
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.projection_tf32
        try:
            if use_cache:
                delta_mm = delta.to(torch.bfloat16)
            for start in range(0, self.n_features, self.m_chunk):
                end = min(start + self.m_chunk, self.n_features)
                if use_cache:
                    update = torch.mm(
                        self.psi_cache[:rows, start:end].T,
                        delta_mm,
                        out_dtype=torch.float32,
                    )
                else:
                    if x is None:
                        raise RuntimeError("The training block is required when psi_cache is disabled")
                    phase = self._project_chunk(x, start, end)
                    update = torch.mm(phase.T, delta)
                theta[start:end].add_(update)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        self._cache_rows = 0

    def map(self, x):
        x = x.to(device=self.device, dtype=torch.float32)
        result = torch.empty(
            (x.size(0), self.n_features), dtype=torch.float32, device=self.device
        )
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.projection_tf32
        try:
            for start in range(0, self.n_features, self.m_chunk):
                end = min(start + self.m_chunk, self.n_features)
                phase = torch.mm(x, self.weight[start:end].T)
                phase.add_(self.bias[start:end]).cos_().mul_(self.scale)
                result[:, start:end].copy_(phase)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        return result
