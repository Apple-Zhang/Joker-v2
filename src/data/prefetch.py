import queue
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass(frozen=True)
class BlockRequest:
    start: int
    size: int
    indices: Optional[torch.Tensor] = None
    payload: Any = None

    @classmethod
    def from_block(cls, block):
        return cls(block.start_ind, block.blk_size, payload=block)


@dataclass
class PrefetchBatch:
    data: torch.Tensor
    request: BlockRequest
    slot: int
    _handle: Any = None

    @property
    def payload(self):
        return self.request.payload

    @property
    def start_ind(self):
        return self.request.start

    @property
    def blk_size(self):
        return self.request.size

    @property
    def label(self):
        return self.payload.label

    @property
    def blk_ind(self):
        return self.payload.blk_ind


@dataclass
class _Handle:
    request: BlockRequest
    slot: int
    staged: bool = False
    launched: bool = False
    error: Optional[BaseException] = None
    h2d_done: Optional[torch.cuda.Event] = None
    h2d_start: Optional[torch.cuda.Event] = None
    compute_done: Optional[torch.cuda.Event] = None


class AsyncBlockPrefetcher:
    def __init__(
        self,
        x: torch.Tensor,
        block_size: int,
        device="cuda:0",
        mode="async",
        profile=False,
    ):
        if x.device.type != "cpu":
            raise ValueError("AsyncBlockPrefetcher expects a CPU source tensor")
        if not x.is_contiguous():
            raise ValueError("AsyncBlockPrefetcher expects contiguous input")
        if x.is_pinned():
            raise ValueError("Pin only block staging buffers, not the full source tensor")
        if mode not in ("async", "sync"):
            raise ValueError(f"Unsupported prefetch mode: {mode}")
        self.x = x
        self.block_size = int(block_size)
        self.device = torch.device(device)
        self.mode = mode
        self.profile = profile
        self.compute_stream = torch.cuda.current_stream(self.device)
        self.copy_stream = torch.cuda.Stream(self.device) if mode == "async" else self.compute_stream
        shape = (2, self.block_size, *x.shape[1:])
        self.host = torch.empty(shape, dtype=x.dtype, pin_memory=True)
        self.gpu = torch.empty(shape, dtype=x.dtype, device=self.device)
        self._tasks = queue.SimpleQueue()
        self._results = queue.SimpleQueue()
        self._staged = {}
        self._free_slots = [0, 1]
        self._copy_pending = {}
        self._slot_compute_done = [None, None]
        self._slot_active = [None, None]
        self._closed = False
        self._worker = None
        self.wait_samples = []
        self.h2d_samples = []
        self.cpu_staging_stall_s = 0.0
        if mode == "async":
            self._worker = threading.Thread(
                target=self._worker_main,
                name="joker-block-staging",
                daemon=True,
            )
            self._worker.start()

    def _worker_main(self):
        while True:
            item = self._tasks.get()
            if item is None:
                return
            handle = item
            request = handle.request
            try:
                out = self.host[handle.slot, : request.size]
                if request.indices is None:
                    out.copy_(self.x.narrow(0, request.start, request.size))
                else:
                    indices = request.indices
                    if indices.device.type != "cpu" or indices.dtype != torch.long:
                        raise ValueError("Prefetch indices must be a CPU int64 tensor")
                    torch.index_select(self.x, 0, indices, out=out)
            except BaseException as exc:
                handle.error = exc
            handle.staged = True
            self._results.put(handle)

    def _reclaim(self, block=False):
        while self._copy_pending:
            slot = next(iter(self._copy_pending))
            event = self._copy_pending[slot]
            if not block and not event.query():
                break
            if block:
                event.synchronize()
            self._copy_pending.pop(slot)
            self._free_slots.append(slot)
            if block:
                break

    def submit(self, request):
        if self._closed:
            raise RuntimeError("Prefetcher is closed")
        if isinstance(request, torch.Tensor):
            request = BlockRequest(0, request.numel(), indices=request)
        if not isinstance(request, BlockRequest):
            request = BlockRequest.from_block(request)
        if request.size < 1 or request.size > self.block_size:
            raise ValueError(f"Invalid block size {request.size}")
        if request.indices is not None and request.indices.numel() != request.size:
            raise ValueError("Request size does not match indices")
        if request.indices is None and request.start + request.size > self.x.size(0):
            raise ValueError("Block exceeds source tensor")
        self._reclaim()
        if not self._free_slots:
            self._reclaim(block=True)
        slot = self._free_slots.pop(0)
        handle = _Handle(request, slot)
        if self.mode == "async":
            self._tasks.put(handle)
        else:
            out = self.host[slot, : request.size]
            if request.indices is None:
                out.copy_(self.x.narrow(0, request.start, request.size))
            else:
                torch.index_select(self.x, 0, request.indices, out=out)
            handle.staged = True
        return handle

    def _await_staging(self, handle):
        if self.mode == "sync" or handle.staged:
            return
        import time

        start = time.perf_counter()
        while not handle.staged:
            result = self._results.get()
            self._staged[id(result)] = result
            staged = self._staged.pop(id(handle), None)
            if staged is not None:
                handle = staged
                break
        self.cpu_staging_stall_s += time.perf_counter() - start
        if handle.error is not None:
            raise RuntimeError("CPU block staging failed") from handle.error

    def activate(self, handle):
        if handle.launched:
            return handle
        self._await_staging(handle)
        if handle.error is not None:
            raise RuntimeError("CPU block staging failed") from handle.error
        slot = handle.slot
        size = handle.request.size
        if self._slot_active[slot] not in (None, handle):
            raise RuntimeError("Release the current GPU block before reusing its slot")
        self._slot_active[slot] = handle
        if self.mode == "async":
            compute_done = self._slot_compute_done[slot]
            if compute_done is not None:
                self.copy_stream.wait_event(compute_done)
            with torch.cuda.stream(self.copy_stream):
                if self.profile:
                    handle.h2d_start = torch.cuda.Event(enable_timing=True)
                    handle.h2d_start.record(self.copy_stream)
                self.gpu[slot, :size].copy_(self.host[slot, :size], non_blocking=True)
                handle.h2d_done = torch.cuda.Event(enable_timing=self.profile)
                handle.h2d_done.record(self.copy_stream)
            self._copy_pending[slot] = handle.h2d_done
        else:
            compute_done = self._slot_compute_done[slot]
            if compute_done is not None:
                compute_done.synchronize()
            if self.profile:
                handle.h2d_start = torch.cuda.Event(enable_timing=True)
                handle.h2d_start.record(self.compute_stream)
            self.gpu[slot, :size].copy_(self.host[slot, :size], non_blocking=False)
            handle.h2d_done = torch.cuda.Event(enable_timing=self.profile)
            handle.h2d_done.record(self.compute_stream)
            self.compute_stream.synchronize()
            self._free_slots.append(slot)
        handle.launched = True
        return handle

    def acquire(self, handle):
        if handle.compute_done is not None:
            raise RuntimeError("Cannot reacquire a released block")
        self.activate(handle)
        slot = handle.slot
        size = handle.request.size
        if self.mode == "async":
            if self.profile:
                wait_start = torch.cuda.Event(enable_timing=True)
                wait_done = torch.cuda.Event(enable_timing=True)
                wait_start.record(self.compute_stream)
            self.compute_stream.wait_event(handle.h2d_done)
            if self.profile:
                wait_done.record(self.compute_stream)
                self.wait_samples.append((wait_start, wait_done))
                self.h2d_samples.append((handle.h2d_start, handle.h2d_done))
        elif self.profile:
            self.wait_samples.append((handle.h2d_start, handle.h2d_done))
            self.h2d_samples.append((handle.h2d_start, handle.h2d_done))
        return PrefetchBatch(self.gpu[slot, :size], handle.request, slot, handle)

    def release(self, batch):
        handle = batch._handle
        if handle is None or handle.compute_done is not None:
            return
        handle.compute_done = torch.cuda.Event()
        handle.compute_done.record(self.compute_stream)
        self._slot_compute_done[batch.slot] = handle.compute_done
        self._slot_active[batch.slot] = None

    def iter_batches(self, blocks):
        iterator = iter(blocks)
        pending = deque()
        for block in iterator:
            pending.append(self.submit(block))
            if len(pending) == 2:
                break
        while pending:
            handle = pending.popleft()
            batch = self.acquire(handle)
            for block in iterator:
                pending.append(self.submit(block))
                break
            if pending:
                self.activate(pending[0])
            try:
                yield batch
            finally:
                self.release(batch)

    def timing_ms(self):
        wait = [start.elapsed_time(end) for start, end in self.wait_samples]
        h2d = [start.elapsed_time(end) for start, end in self.h2d_samples]
        return {"h2d_wait_ms": wait, "h2d_copy_ms": h2d}

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._worker is not None:
            self._tasks.put(None)
            self._worker.join()
        if self.mode == "async":
            self.copy_stream.synchronize()
        self.compute_stream.synchronize()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
