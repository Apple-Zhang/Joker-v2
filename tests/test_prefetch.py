import random

import pytest
import torch

from criterion.collections import SquaredHinge
from data.prefetch import AsyncBlockPrefetcher, BlockRequest
from joker import InexactJoker
from kernels.kernel import KeLaplace


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode,steps", [("async", 500), ("sync", 20)])
def test_prefetch_matches_synchronous_slices_and_indices(mode, steps):
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(517, 11, generator=generator)
    x_gpu = x.cuda()
    rng = random.Random(17)
    requests = []
    for i in range(steps):
        if i % 3 == 0:
            size = 64 if i % 7 else 37
            start = rng.randrange(x.size(0) - size + 1)
            requests.append(BlockRequest(start, size))
        else:
            size = 1 + i % 64
            indices = torch.randperm(x.size(0), generator=generator)[:size]
            requests.append(BlockRequest(0, size, indices=indices))
    actual = []
    with AsyncBlockPrefetcher(x, 64, mode=mode, profile=(mode == "async")) as prefetcher:
        for request in requests:
            handle = prefetcher.submit(request)
            batch = prefetcher.acquire(handle)
            actual.append(batch.data.clone())
            if request.indices is None:
                actual[-1].sub_(x_gpu[request.start : request.start + request.size])
            else:
                actual[-1].sub_(x_gpu[request.indices])
            prefetcher.release(batch)
        worker = prefetcher._worker
    assert worker is None or not worker.is_alive()
    corruption = torch.stack([value.abs().max() for value in actual])
    assert corruption.max().item() == 0.0
    if mode == "async":
        timings = prefetcher.timing_ms()
        assert len(timings["h2d_wait_ms"]) == steps
        assert len(timings["h2d_copy_ms"]) == steps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefetch_rejects_invalid_requests_and_closes_after_error():
    x = torch.randn(32, 3)
    with AsyncBlockPrefetcher(x, 8) as prefetcher:
        with pytest.raises(ValueError, match="Invalid block size"):
            prefetcher.submit(BlockRequest(0, 9))
        with pytest.raises(ValueError, match="exceeds source"):
            prefetcher.submit(BlockRequest(30, 8))
        with pytest.raises(ValueError, match="does not match"):
            prefetcher.submit(BlockRequest(0, 2, indices=torch.arange(3)))
    assert not prefetcher._worker.is_alive()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["async", "sync"])
def test_out_of_core_fit_matches_incore(mode):
    x = torch.randn(70, 4)
    y = torch.sign(torch.randn(70, 2)).clamp_min(-1)
    models = []
    for incore in (True, False):
        torch.manual_seed(91)
        model = InexactJoker(
            x, y, torch.float32, KeLaplace(0.2), SquaredHinge(1.0),
            n_features=24, opt_blksz=16, data_blksz=16, device="cuda",
            incore=incore, prefetch_mode=mode, use_graph=False, quiet=True,
        )
        model.fit(5, verbose_freq=0)
        models.append(model)
    reference, streamed = models
    torch.testing.assert_close(streamed.alpha, reference.alpha, rtol=0, atol=0)
    torch.testing.assert_close(streamed.beta, reference.beta, rtol=0, atol=0)
    assert streamed._train_prefetcher is None
    assert streamed.x.device.type == "cpu"
    assert streamed.y.is_cuda
