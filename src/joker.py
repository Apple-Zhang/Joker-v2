import random
import time
from collections import deque

import torch
from tqdm import tqdm

from criterion.collections import LogLoss
from data.blk import NormalBlocks, data_to_blocks
from data.prefetch import AsyncBlockPrefetcher, PrefetchBatch
from kernels.flash import FlashDotKernelBackend
from kernels.rff import ChunkedRFFBackend
from kernels.kernel import (
    KeArcCos,
    KeLaplace,
    KeMatern12,
    KeRBF,
    KeStudenT,
    KernelMatvecOperator,
)
from optim import make_optimizer


def _auto_incore(x, device):
    if x.is_cuda or torch.device(device).type != "cuda":
        return True
    free_bytes, _ = torch.cuda.mem_get_info(torch.device(device))
    nbytes = x.numel() * x.element_size()
    return nbytes < min(4 << 30, free_bytes // 4)


class Joker:
    def __init__(
        self,
        x,
        y,
        dtype,
        kernel,
        criterion,
        data_blksz=2048,
        opt_blksz=512,
        device="cuda:0",
        incore=True,
        optim="superadmm",
        **kwargs,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.criterion = criterion
        self.c = criterion.c
        self.kernel = kernel
        self.n_train = x.size(0)
        self.n_target = 1 if y.dim() == 1 else y.size(1)
        self.data_blksz = data_blksz
        self.opt_blksz = opt_blksz
        self.precision_schedule = kwargs.get("precision_schedule", "bf16")
        seed = int(kwargs.get("seed", 42))
        random.seed(seed)
        if incore == "auto":
            incore = True
        self.x = x.to(self.device) if incore else x
        self.y = y.to(self.device) if incore or kwargs.get("labels_incore", False) else y
        backend = kwargs.get("kernel_backend", "auto")
        flash_eligible = (
            type(self) is Joker
            and self.x.is_cuda
            and dtype == torch.float32
            and isinstance(kernel, (KeRBF, KeMatern12, KeStudenT, KeArcCos))
        )
        use_flash = backend == "flash" or (backend == "auto" and flash_eligible)
        if use_flash and not flash_eligible:
            raise ValueError("Flash exact backend requires in-core FP32 CUDA data and a dot-product kernel")
        if kwargs.get("physical_shuffle", use_flash):
            generator = torch.Generator(device=self.x.device)
            generator.manual_seed(seed)
            permutation = torch.randperm(
                self.n_train, generator=generator, device=self.x.device
            )
            self.x = self.x.index_select(0, permutation).contiguous()
            self.y = self.y.index_select(0, permutation).contiguous()
        self.opt_blocks = data_to_blocks(self.x, self.y, opt_blksz, "optim")
        self.data_blocks = data_to_blocks(self.x, self.y, data_blksz, "normal")
        if isinstance(criterion, LogLoss):
            lower = float(criterion.box_lower)
            upper = float(criterion.box_upper)
            initial = min(upper, max(lower, criterion.c / max(self.n_train, 1)))
            self.alpha = torch.full(
                (self.n_train, self.n_target), initial, dtype=dtype, device=self.device
            )
            self.alpha.mul_(self.y.to(device=self.device, dtype=dtype))
        else:
            self.alpha = torch.zeros(
                (self.n_train, self.n_target), dtype=dtype, device=self.device
            )
        self.beta = torch.zeros_like(self.alpha)
        if use_flash:
            storage = kwargs.get("storage_dtype", torch.bfloat16)
            if isinstance(storage, str):
                storage = {
                    "bf16": torch.bfloat16,
                    "fp16": torch.float16,
                    "tf32": torch.float32,
                    "fp32": torch.float32,
                }[storage]
            self.kernel = FlashDotKernelBackend(
                kernel,
                device=self.device,
                storage_dtype=storage,
                allow_tf32=kwargs.get("allow_tf32", True),
                block_size=opt_blksz,
                n_target=self.n_target,
                prepare_fp32=self.precision_schedule != "bf16",
                split_n=kwargs.get("split_n"),
                num_warps=kwargs.get("kernel_warps", 4),
                num_stages=kwargs.get("kernel_stages", 2),
            ).init_training(self.x)
        if isinstance(criterion, LogLoss) and type(self) is Joker:
            for block in self.data_blocks:
                alpha_block = self.alpha[block.start_ind : block.start_ind + block.blk_size]
                self._update_beta(torch.zeros_like(alpha_block), alpha_block, block)
        self.sv_tol = kwargs.get("sv_tol")
        if self.sv_tol is None:
            self.sv_tol = float(criterion.eps) if isinstance(criterion, LogLoss) else 0.0
        self._sv_cache = None
        self.n_sv = self.n_train
        self.pred_fcn = self._eval_fcn
        opt_keys = (
            "admm_max_iter", "alpha", "kkt_tol", "eps_abs", "eps_rel",
            "cg_tol", "cg_max_iter", "cg_steps", "window", "collect_stats",
            "stop_mode", "eps_target", "rbound", "rho0", "sigma", "guard",
            "use_graph", "compile_pcg", "admm_verbose",
        )
        opt_kw = {key: kwargs[key] for key in opt_keys if key in kwargs}
        if "admm_verbose" in opt_kw:
            opt_kw["verbose"] = opt_kw.pop("admm_verbose")
        opt_kw["main_block_size"] = opt_blksz
        self.optim = make_optimizer(optim, **opt_kw)
        if not kwargs.get("quiet", False):
            print(f"Kernel: {self.kernel}")
            print(f"Block size: {opt_blksz}; data/eval block size: {data_blksz}")
            print(f"Criterion: {criterion}; dtype: {dtype}; device: {self.device}")
            print(f"Optimizer: {self.optim}")

    @torch.no_grad()
    def gram(self, block):
        if isinstance(self.kernel, FlashDotKernelBackend):
            return self.kernel.dense_block(
                block.start_ind, block.start_ind + block.blk_size
            )
        data = block.data.to(self.device, dtype=self.dtype)
        return KernelMatvecOperator(
            self.kernel.kernel_matvec, data, kernel=self.kernel
        )

    @torch.no_grad()
    def kgrad(self, block):
        return self.beta.narrow(0, block.start_ind, block.blk_size)

    @torch.no_grad()
    def gram_and_grad(self, block):
        K_blk = self.gram(block)
        alpha = self.alpha.narrow(0, block.start_ind, block.blk_size)
        return K_blk, self.kgrad(block) - K_blk @ alpha

    @torch.no_grad()
    def predict(self, x, y=None):
        x = x.to(device=self.device, dtype=self.dtype)
        if isinstance(self.kernel, FlashDotKernelBackend):
            return self.pred_fcn(x)
        if y is None:
            y = torch.zeros(
                (x.size(0), self.n_target), device=self.device, dtype=self.dtype
            )
        else:
            y = y.to(device=self.device, dtype=self.dtype)
        return self.predict_blk(data_to_blocks(x, y, self.data_blksz, "normal"))

    @torch.no_grad()
    def predict_blk(self, data_blk):
        if isinstance(self.kernel, FlashDotKernelBackend):
            return self.pred_fcn(data_blk[0].data_store)
        use_sv = type(self) is Joker
        if use_sv:
            self._sv_cache = self._gather_sv()
        try:
            prediction = torch.zeros(
                (data_blk.data_num, self.n_target),
                device=self.device,
                dtype=self.dtype,
            )
            for block in data_blk:
                prediction[block.blk_ind] = self.pred_fcn(block.data)
            return prediction
        finally:
            if use_sv:
                self._sv_cache = None

    @torch.no_grad()
    def fit(
        self,
        max_iter,
        max_iter_subprob=1,
        max_region_size=1024.0,
        region_shrink_freq=1000,
        region_shrink_rate=0.5,
        blk_strategy="random",
        val_x=None,
        val_y=None,
        metric=None,
        verbose_freq=500,
        verbose_primal_dual=False,
        **kwargs,
    ):
        self.avg_alpha = self.alpha.clone()
        self.avg_beta = self.beta.clone()
        if val_x is not None and val_y is not None:
            val_blk = self._make_validation_blocks(val_x, val_y)
        else:
            val_blk = None
        warm_iters = max_iter // 2
        switch_iter = max_iter * 85 // 100
        self.fit_history = []
        self._prof = {"n": 0}
        start_time = time.perf_counter()
        eval_time_total = 0.0
        progress = tqdm(range(max_iter), disable=not kwargs.get("progress", False))
        for e in progress:
            if (
                e == switch_iter
                and self.precision_schedule in ("bf16_tf32", "bf16_fp32")
                and isinstance(self.kernel, FlashDotKernelBackend)
            ):
                self.kernel.switch_precision(
                    torch.float32, allow_tf32=self.precision_schedule == "bf16_tf32"
                )
            self._fit_one_block(blk_strategy, max_iter_subprob, max_region_size)
            if e >= warm_iters:
                t = 1.0 / (e - warm_iters + 1)
                self.avg_alpha.mul_(1.0 - t).add_(self.alpha, alpha=t)
                self.avg_beta.mul_(1.0 - t).add_(self.beta, alpha=t)
            else:
                self.avg_alpha.copy_(self.alpha)
                self.avg_beta.copy_(self.beta)
            if verbose_freq > 0 and (e + 1) % verbose_freq == 0:
                self._sync()
                eval_start = time.perf_counter()
                item = {}
                if val_blk is not None:
                    loss, val_metric = self.validation(val_blk, metric)
                    item["loss"] = f"{loss:.6f}"
                    item.update({k: f"{v:.6g}" for k, v in val_metric.items()})
                    coef = self._pred_coef()
                    magnitude = coef.abs().amax(dim=1)
                    self.n_sv = int((magnitude > self.sv_tol).sum().item())
                    item["n_sv"] = self.n_sv
                item["amax"] = f"{self.alpha.abs().max().item():.3e}"
                item["bmax"] = f"{self.beta.abs().max().item():.3e}"
                item["finite"] = int(bool(torch.isfinite(self.alpha).all() & torch.isfinite(self.beta).all()))
                if verbose_primal_dual:
                    primal, dual = self.eval_primal_dual()
                    item.update(obj_p=primal, obj_d=dual, gap=primal - dual)
                now = time.perf_counter()
                eval_time_total += now - eval_start
                record = {
                    "iter": e + 1,
                    "time": now - start_time,
                    "train_time": now - start_time - eval_time_total,
                    "eval_time": eval_time_total,
                    **item,
                }
                self.fit_history.append(record)
                progress.set_postfix(**item)
        self._sync()
        self.fit_time = time.perf_counter() - start_time
        return self

    def _make_validation_blocks(self, val_x, val_y):
        val_x = val_x.to(device=self.device, dtype=self.dtype)
        val_y = val_y.to(device=self.device, dtype=self.dtype)
        return data_to_blocks(val_x, val_y, self.data_blksz, "normal")

    @torch.no_grad()
    def validation(self, val_blk, metric=None):
        prediction = self.predict_blk(val_blk)
        target = val_blk[0].label_store.to(device=self.device, dtype=self.dtype)
        if target.dim() == 1:
            target = target.unsqueeze(1)
        phi = self.criterion.primal_obj(prediction, target)
        loss = (phi if phi.ndim == 0 else phi.sum()).item() / (val_blk.data_num * self.c)
        return loss, metric(prediction) if metric is not None else {}

    @torch.no_grad()
    def eval_primal_dual(self):
        primal = torch.zeros((), device=self.device, dtype=self.dtype)
        dual = torch.zeros((), device=self.device, dtype=self.dtype)
        for block in self.data_blocks:
            label = block.label.to(self.device, dtype=self.dtype)
            sl = slice(block.start_ind, block.start_ind + block.blk_size)
            primal = primal + self.criterion.primal_obj(self.beta[sl], label)
            dual = dual + self.criterion(self.alpha[sl], label).sum()
        regularization = 0.5 * (self.alpha * self.beta).sum()
        primal = primal + regularization
        dual = -(dual + regularization)
        return primal.item(), dual.item()

    def _pred_coef(self):
        return getattr(self, "avg_alpha", self.alpha)

    @torch.no_grad()
    def _gather_sv(self):
        coef = self._pred_coef()
        magnitude = coef.abs().amax(dim=1)
        mask = magnitude > self.sv_tol
        n_sv = int(mask.sum().item())
        self.n_sv = n_sv
        if n_sv == 0:
            return None, None
        indices = mask.nonzero(as_tuple=False).view(-1)
        x_sv = self.x.index_select(0, indices).to(device=self.device, dtype=self.dtype)
        alpha_sv = coef.index_select(0, indices)
        return x_sv, alpha_sv

    @torch.no_grad()
    def _eval_fcn(self, x):
        x_sv, alpha_sv = self._sv_cache if self._sv_cache is not None else self._gather_sv()
        if x_sv is None:
            return torch.zeros((x.size(0), self.n_target), device=self.device, dtype=self.dtype)
        return self.kernel.kernel_matvec(x, x_sv, alpha_sv)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _update_beta(self, old_alpha, new_alpha, block):
        delta = new_alpha - old_alpha
        if isinstance(self.kernel, FlashDotKernelBackend):
            update = self.kernel.block_update(
                block.start_ind, block.start_ind + block.blk_size, delta
            )
            self.beta.add_(update)
            return
        data = block.data.to(self.device, dtype=self.dtype)
        if self.x.device == data.device and self.x.dtype == data.dtype:
            self.beta.add_(self.kernel.kernel_matvec(self.x, data, delta))
            return
        for x_block in self.data_blocks:
            xb = x_block.data.to(self.device, dtype=self.dtype)
            sl = slice(x_block.start_ind, x_block.start_ind + x_block.blk_size)
            self.beta[sl] += self.kernel.kernel_matvec(xb, data, delta)

    @torch.no_grad()
    def _update_model(self, new_alpha, block):
        sl = slice(block.start_ind, block.start_ind + block.blk_size)
        old_alpha = self.alpha[sl]
        self._update_beta(old_alpha, new_alpha, block)
        self.alpha[sl].copy_(new_alpha)

    def _sample_block(self, blk_strategy):
        if blk_strategy == "random":
            return self.opt_blocks.random_pick()
        if blk_strategy in ("cyclic", "cylic"):
            return self.opt_blocks.next()
        raise NotImplementedError(f"Unsupported block strategy: {blk_strategy}")

    def _next_opt_block(self, blk_strategy):
        return self._sample_block(blk_strategy)

    def _release_opt_block(self, block):
        pass

    @torch.no_grad()
    def _fit_one_block(self, blk_strategy, max_iter_subprob, max_region_size, **kwargs):
        block = self._next_opt_block(blk_strategy)
        sl = slice(block.start_ind, block.start_ind + block.blk_size)
        alpha = self.alpha[sl]
        label = block.label.to(self.device, dtype=self.dtype)
        timers = getattr(self, "_component_timers", None)
        start_event = None
        if timers is not None:
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        with torch.profiler.record_function("1_BACKEND_K_BB"):
            K_blk = self.gram(block)
        if start_event is not None:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            timers["1_BACKEND_K_BB"].append((start_event, end_event))
        start_event = None
        if timers is not None:
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        with torch.profiler.record_function("2_BACKEND_CROSS_TERM"):
            K_grad_rest = self.kgrad(block) - K_blk @ alpha
        if start_event is not None:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            timers["2_BACKEND_CROSS_TERM"].append((start_event, end_event))
        start_event = None
        if timers is not None:
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        with torch.profiler.record_function("3_DWADMM_TOTAL"):
            new_alpha = self.optim.minimize(
                self.criterion,
                K_blk,
                K_grad_rest,
                alpha,
                label,
                max_iter=max_iter_subprob,
                max_region_size=max_region_size,
                **kwargs,
            )
        if start_event is not None:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            timers["3_DWADMM_TOTAL"].append((start_event, end_event))
        start_event = None
        if timers is not None:
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        with torch.profiler.record_function("4_BACKEND_STATE_UPDATE"):
            self._update_model(new_alpha, block)
        if start_event is not None:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            timers["4_BACKEND_STATE_UPDATE"].append((start_event, end_event))
        self._prof["n"] += 1
        self._release_opt_block(block)


class InexactJoker(Joker):
    def __init__(
        self,
        x,
        y,
        dtype,
        kernel,
        criterion,
        n_features,
        data_blksz=8192,
        opt_blksz=1024,
        device="cuda:0",
        feature_type="rff",
        optim="superadmm",
        **kwargs,
    ):
        incore = kwargs.pop("incore", "auto")
        if incore == "auto":
            incore = _auto_incore(x, device)
        if not incore and not x.is_cuda:
            if kwargs.get("physical_shuffle", False):
                raise ValueError("Out-of-core training does not physically shuffle the full dataset")
            kwargs["labels_incore"] = True
        self.incore = bool(incore)
        self.prefetch_mode = kwargs.get("prefetch_mode", "async")
        self.prefetch_profile = kwargs.get("prefetch_profile", False)
        self.eval_blksz = kwargs.get("eval_blksz", 4096)
        self._train_prefetcher = None
        self._prefetch_queue = deque()
        super().__init__(
            x, y, dtype, kernel, criterion, data_blksz, opt_blksz,
            device=device, incore=incore, optim=optim, **kwargs,
        )
        self.rff_backend = None
        if (
            feature_type == "rff"
            and dtype == torch.float32
            and self.device.type == "cuda"
            and isinstance(kernel, (KeRBF, KeLaplace))
        ):
            self.rff_backend = ChunkedRFFBackend(
                kernel,
                x.size(1),
                n_features,
                block_size=opt_blksz,
                workspace_rows=max(opt_blksz, kwargs.get("eval_blksz", 4096)),
                n_target=self.n_target,
                device=self.device,
                m_chunk=kwargs.get("m_chunk", 16384),
                cache_cap_bytes=kwargs.get("psi_cache_cap_mib", 1024) << 20,
                projection_precision=kwargs.get("rff_projection_precision", "auto"),
                allow_tf32=kwargs.get("allow_tf32", True),
            )
        else:
            self.kernel.init_inexact(
                x.size(1), n_features, inexact_type=feature_type,
                device=device, dtype=dtype,
            )
        self.beta = torch.zeros(
            (n_features, self.n_target), dtype=dtype, device=device
        )
        if isinstance(criterion, LogLoss):
            for block in self.data_blocks:
                sl = slice(block.start_ind, block.start_ind + block.blk_size)
                self._update_beta(torch.zeros_like(self.alpha[sl]), self.alpha[sl], block)
        self.pred_fcn = self._eval_fcn

    def _make_validation_blocks(self, val_x, val_y):
        return data_to_blocks(val_x, val_y, self.eval_blksz, "normal")

    @torch.no_grad()
    def predict(self, x, y=None):
        if y is None:
            y = torch.empty((x.size(0), 0), dtype=self.dtype, device=x.device)
        return self.predict_blk(data_to_blocks(x, y, self.eval_blksz, "normal"))

    def _prediction_batches(self, data_blk):
        data_store = data_blk[0].data_store
        if not data_store.is_cuda and self.device.type == "cuda":
            with AsyncBlockPrefetcher(
                data_store,
                data_blk.block_size,
                self.device,
                mode=self.prefetch_mode,
            ) as prefetcher:
                for batch in prefetcher.iter_batches(data_blk):
                    yield batch, self._eval_fcn(batch.data)
        else:
            for block in data_blk:
                yield block, self._eval_fcn(block.data)

    @torch.no_grad()
    def predict_blk(self, data_blk):
        prediction = torch.empty(
            (data_blk.data_num, self.n_target), device=self.device, dtype=self.dtype
        )
        for block, values in self._prediction_batches(data_blk):
            sl = slice(block.start_ind, block.start_ind + block.blk_size)
            prediction[sl].copy_(values)
        return prediction

    def fit(self, *args, **kwargs):
        if not self.x.is_cuda and self.device.type == "cuda":
            self._train_prefetcher = AsyncBlockPrefetcher(
                self.x,
                self.opt_blksz,
                self.device,
                mode=self.prefetch_mode,
                profile=self.prefetch_profile,
            )
        try:
            return super().fit(*args, **kwargs)
        finally:
            if self._train_prefetcher is not None:
                self._train_prefetcher.close()
                self.prefetch_stats = {
                    **self._train_prefetcher.timing_ms(),
                    "cpu_staging_stall_s": self._train_prefetcher.cpu_staging_stall_s,
                }
                self._train_prefetcher = None
                self._prefetch_queue.clear()

    def _next_opt_block(self, blk_strategy):
        if self._train_prefetcher is None:
            return self._sample_block(blk_strategy)
        while len(self._prefetch_queue) < 2:
            self._prefetch_queue.append(
                self._train_prefetcher.submit(self._sample_block(blk_strategy))
            )
        handle = self._prefetch_queue.popleft()
        batch = self._train_prefetcher.acquire(handle)
        self._prefetch_queue.append(
            self._train_prefetcher.submit(self._sample_block(blk_strategy))
        )
        self._train_prefetcher.activate(self._prefetch_queue[0])
        return batch

    def _release_opt_block(self, block):
        if isinstance(block, PrefetchBatch) and self._train_prefetcher is not None:
            self._train_prefetcher.release(block)

    @torch.no_grad()
    def gram(self, block):
        data = block.data.to(self.device, dtype=self.dtype)
        if self.rff_backend is not None:
            self._rff_data = data
            K_blk, self._rff_cross = self.rff_backend.forward_train(data, self.beta)
            return K_blk
        self._current_feat = self.feature(data)
        return self._current_feat @ self._current_feat.T

    @torch.no_grad()
    def kgrad(self, block):
        if self.rff_backend is not None:
            return self._rff_cross
        return self._current_feat @ self.beta

    @torch.no_grad()
    def feature(self, x):
        return self.kernel.apply_inexact_map(x)

    @torch.no_grad()
    def _eval_fcn(self, x):
        x = x.to(self.device, dtype=self.dtype)
        if self.rff_backend is not None:
            return self.rff_backend.forward(x, self.beta)
        return self.feature(x) @ self.beta

    @torch.no_grad()
    def _update_beta(self, old_alpha, new_alpha, block):
        data = getattr(self, "_rff_data", None)
        if data is None:
            data = block.data.to(self.device, dtype=self.dtype)
        delta = new_alpha - old_alpha
        if self.rff_backend is not None:
            self.rff_backend.update_theta(self.beta, delta, x=data)
            self._rff_data = None
            return
        self.beta.add_(self.feature(data).T @ delta)

    @torch.no_grad()
    def eval_primal_dual(self):
        primal = torch.zeros((), device=self.device, dtype=self.dtype)
        dual = torch.zeros((), device=self.device, dtype=self.dtype)
        eval_blocks = data_to_blocks(self.x, self.y, self.eval_blksz, "normal")
        for block, prediction in self._prediction_batches(eval_blocks):
            label = block.label.to(self.device, dtype=self.dtype)
            sl = slice(block.start_ind, block.start_ind + block.blk_size)
            primal = primal + self.criterion.primal_obj(prediction, label)
            dual = dual + self.criterion(self.alpha[sl], label).sum()
        regularization = 0.5 * self.beta.square().sum()
        return (primal + regularization).item(), (-(dual + regularization)).item()
