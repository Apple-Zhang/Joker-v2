import math

import torch
import triton

from .kernel import KeArcCos, KeMatern12, KeRBF, KeStudenT
from .triton_dot import _flash_dot_matvec_hoisted_kernel, _flash_dot_matvec_kernel


class FlashDotKernelBackend:
    def __init__(
        self,
        kernel,
        device="cuda:0",
        storage_dtype=torch.bfloat16,
        allow_tf32=True,
        block_size=2048,
        n_target=1,
        prepare_fp32=False,
        hoisted=False,
        split_n=None,
        num_warps=4,
        num_stages=2,
    ):
        self.kernel = kernel
        self.name = kernel.name
        self.device = torch.device(device)
        self.storage_dtype = storage_dtype
        self.allow_tf32 = allow_tf32
        self.block_size = block_size
        self.n_target = n_target
        self.hoisted = hoisted
        self.split_n_override = split_n
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.kernel_type = self._kernel_type(kernel)
        self.arc_order = getattr(kernel, "order", 0)
        self.gamma = float(getattr(kernel, "gamma", 1.0))
        self._buffers = {}
        self.last_compiled = None
        self.x_fp32 = None
        self.x_dev = None
        self.x_dev_fp32 = None
        if prepare_fp32:
            self.x_dev_fp32 = self._pad(self.x_fp32, torch.float32)

    @staticmethod
    def _kernel_type(kernel):
        if isinstance(kernel, KeRBF):
            return 0
        if isinstance(kernel, KeMatern12):
            return 1
        if isinstance(kernel, KeStudenT):
            return 2
        if isinstance(kernel, KeArcCos):
            return 3
        raise TypeError(f"FlashDotKernelBackend does not support {type(kernel).__name__}")

    def __call__(self, x, y):
        return self.kernel(x, y)

    def __repr__(self):
        return (
            f"FlashDotKernelBackend({self.name}, storage={self.storage_dtype}, "
            f"allow_tf32={self.allow_tf32})"
        )

    def _stats(self, x_fp32):
        norm2 = (x_fp32 * x_fp32).sum(dim=1)
        if self.kernel_type == 0:
            return -self.gamma * math.log2(math.e) * norm2, self._dummy
        if self.kernel_type in (1, 2):
            return norm2, self._dummy
        norm = norm2.sqrt()
        inv = torch.where(norm > 0, norm.reciprocal(), torch.zeros_like(norm))
        return norm, inv

    def _pad(self, x, dtype):
        if x is None:
            return None
        out = torch.zeros(
            (x.size(0), self.d_pad), device=x.device, dtype=dtype
        )
        out[:, : self.d].copy_(x.to(dtype=dtype))
        return out

    def init_training(self, x):
        if not x.is_cuda:
            raise ValueError("Flash backend requires CUDA training data")
        self.device = x.device
        self.n, self.d = x.shape
        self.d_pad = max(32, triton.next_power_of_2(self.d))
        if self.d_pad - self.d >= 32:
            self.d_pad = ((self.d + 31) // 32) * 32
        self._dummy = torch.zeros(1, dtype=torch.float32, device=x.device)
        self.x_fp32 = x.to(dtype=torch.float32).contiguous()
        self.stat, self.aux = self._stats(self.x_fp32)
        self.x_dev = self._pad(self.x_fp32, self.storage_dtype)
        if self.x_dev_fp32 is not None:
            self.x_dev_fp32 = self._pad(self.x_fp32, torch.float32)
        cross_split = self.split_n_override or self.auto_split(self.block_size, self.n, self.device)
        state_split = self.auto_split(self.n, self.block_size, self.device)
        self.partial_out, self.cross_out = self._get_buffer(
            "cross", self.block_size, self.n_target, cross_split
        )
        self.state_partial, self.state_out = self._get_buffer(
            "state", self.n, self.n_target, state_split
        )
        return self

    def _get_buffer(self, key, rows, n_target, split):
        cache_key = (key, rows, n_target, split, self.device.index)
        if cache_key not in self._buffers:
            partial = torch.empty(
                (split, rows, n_target), dtype=torch.float32, device=self.device
            )
            out = (
                torch.empty((rows, n_target), dtype=torch.float32, device=self.device)
                if split > 1
                else None
            )
            self._buffers[cache_key] = (partial, out)
        return self._buffers[cache_key]

    @staticmethod
    def auto_split(n_rows, n_cols, device):
        row_tiles = triton.cdiv(n_rows, 64)
        col_tiles = triton.cdiv(n_cols, 64)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        ratio = max(1, (4 * sms) // max(row_tiles, 1))
        split = min(32, 1 << (ratio.bit_length() - 1))
        return max(1, min(split, col_tiles))

    def _launch(
        self,
        r,
        c,
        values,
        r_stat,
        c_stat,
        r_aux,
        c_aux,
        n_rows,
        n_cols,
        n_target,
        split,
        out_rows,
        partial,
        out,
        self_gram=False,
        r_index_offset=0,
        c_index_offset=0,
    ):
        n_c_tiles = triton.cdiv(n_cols, 64)
        grid = (triton.cdiv(n_rows, 64), split, n_target)
        if self.hoisted:
            launcher = _flash_dot_matvec_hoisted_kernel
            extra = {"D_LOAD": triton.next_power_of_2(self.d_pad)}
        else:
            launcher = _flash_dot_matvec_kernel
            extra = {"D_CHUNKS": self.d_pad // 32, "BLOCK_D": 32}
        self.last_compiled = launcher[grid](
            r,
            c,
            values,
            r_stat,
            c_stat,
            r_aux,
            c_aux,
            partial,
            n_rows,
            n_cols,
            out_rows,
            n_target,
            self.gamma,
            self.d_pad,
            n_c_tiles,
            r_index_offset,
            c_index_offset,
            BLOCK_R=64,
            BLOCK_C=64,
            SPLIT_N=split,
            KERNEL_TYPE=self.kernel_type,
            ARC_ORDER=self.arc_order,
            ALLOW_TF32=self.allow_tf32,
            SELF_GRAM=self_gram,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            **extra,
        )
        if split == 1:
            return partial[0, :n_rows]
        torch.sum(partial[:, :n_rows], dim=0, out=out[:n_rows])
        return out[:n_rows]

    def block_cross(self, start, end, values):
        values = values.contiguous()
        n_rows = end - start
        split = self.split_n_override or self.auto_split(self.block_size, self.n, self.device)
        partial, out = self.partial_out, self.cross_out
        if values.size(1) != self.n_target:
            partial, out = self._get_buffer(
                ("cross_dynamic", self.block_size), self.block_size, values.size(1), split
            )
        return self._launch(
            self.x_dev[start:end],
            self.x_dev,
            values,
            self.stat[start:end],
            self.stat,
            self.aux[start:end] if self.kernel_type == 3 else self.aux,
            self.aux,
            n_rows,
            self.n,
            values.size(1),
            split,
            self.block_size,
            partial,
            out,
            self_gram=True,
            r_index_offset=start,
        )

    def block_update(self, start, end, delta):
        delta = delta.contiguous()
        split = self.auto_split(self.n, self.block_size, self.device)
        partial, out = self.state_partial, self.state_out
        if delta.size(1) != self.n_target:
            partial, out = self._get_buffer(
                ("state_dynamic", self.n), self.n, delta.size(1), split
            )
        return self._launch(
            self.x_dev,
            self.x_dev[start:end],
            delta,
            self.stat,
            self.stat[start:end],
            self.aux,
            self.aux[start:end] if self.kernel_type == 3 else self.aux,
            self.n,
            end - start,
            delta.size(1),
            split,
            self.n,
            partial,
            out,
            self_gram=True,
            c_index_offset=start,
        )

    def kernel_matvec(self, x_i, x_j, v_j):
        squeeze = v_j.dim() == 1
        if squeeze:
            v_j = v_j.unsqueeze(1)
        if not x_i.is_cuda or x_i.dtype == torch.float64 or v_j.dtype == torch.float64:
            out = self.kernel.kernel_matvec(x_i, x_j, v_j)
            return out.squeeze(1) if squeeze else out
        x_i_fp32 = x_i.to(dtype=torch.float32).contiguous()
        x_j_fp32 = x_j.to(dtype=torch.float32).contiguous()
        old_n = getattr(self, "n", None)
        old_d = getattr(self, "d", None)
        old_pad = getattr(self, "d_pad", None)
        self.d = x_i.size(1)
        self.d_pad = max(32, ((self.d + 31) // 32) * 32)
        if not hasattr(self, "_dummy") or self._dummy.device != x_i.device:
            self._dummy = torch.zeros(1, dtype=torch.float32, device=x_i.device)
        r = self._pad(x_i_fp32, self.storage_dtype)
        c = self._pad(x_j_fp32, self.storage_dtype)
        r_stat, r_aux = self._stats(x_i_fp32)
        c_stat, c_aux = self._stats(x_j_fp32)
        values = v_j.to(device=x_i.device, dtype=torch.float32).contiguous()
        split = self.auto_split(x_i.size(0), x_j.size(0), x_i.device)
        partial, out = self._get_buffer(
            ("generic", x_i.size(0), x_j.size(0)),
            x_i.size(0),
            values.size(1),
            split,
        )
        result = self._launch(
            r,
            c,
            values,
            r_stat,
            c_stat,
            r_aux,
            c_aux,
            x_i.size(0),
            x_j.size(0),
            values.size(1),
            split,
            x_i.size(0),
            partial,
            out,
            self_gram=x_i is x_j,
        )
        self.n, self.d, self.d_pad = old_n, old_d, old_pad
        return result.squeeze(1) if squeeze else result

    def dense_block(self, start, end):
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            x_blk = self.x_fp32[start:end]
            return self.kernel(x_blk, x_blk)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32

    def prepare_precision_switch(self):
        self.x_dev_fp32 = self._pad(self.x_fp32, torch.float32)

    def switch_precision(self, storage_dtype, allow_tf32=True):
        if storage_dtype == torch.float32 and self.x_dev_fp32 is None:
            self.prepare_precision_switch()
        self.storage_dtype = storage_dtype
        self.allow_tf32 = allow_tf32
        self.x_dev = self.x_dev_fp32 if storage_dtype == torch.float32 else self._pad(
            self.x_fp32, storage_dtype
        )

    def init_inexact(self, *args, **kwargs):
        return self.kernel.init_inexact(*args, **kwargs)

    @property
    def apply_inexact_map(self):
        return self.kernel.apply_inexact_map


class FlashRBFBackend(FlashDotKernelBackend):
    def __init__(self, gamma=1.0, **kwargs):
        super().__init__(KeRBF(gamma), **kwargs)
