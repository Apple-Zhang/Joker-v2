import random

import pytest
import torch

from criterion.collections import SquaredHinge
from data.prefetch import AsyncBlockPrefetcher, BlockRequest
from joker import InexactJoker, _auto_incore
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
            n_features=24, opt_blksz=16, data_blksz=16, eval_blksz=24, device="cuda",
            incore=incore, prefetch_mode=mode, use_graph=False, quiet=True,
        )
        model.fit(5, verbose_freq=0)
        models.append(model)
    reference, streamed = models
    torch.testing.assert_close(streamed.alpha, reference.alpha, rtol=0, atol=0)
    torch.testing.assert_close(streamed.beta, reference.beta, rtol=0, atol=0)
    torch.testing.assert_close(streamed.predict(x, y), reference.predict(x, y), rtol=0, atol=0)
    assert streamed.eval_primal_dual() == reference.eval_primal_dual()
    assert streamed._train_prefetcher is None
    assert streamed.x.device.type == "cpu"
    assert streamed.y.is_cuda


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_auto_incore_uses_size_and_free_memory(monkeypatch):
    x = torch.randn(8, 4)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16 << 30, 24 << 30))
    assert _auto_incore(x, "cuda")
    monkeypatch.setattr(torch.Tensor, "numel", lambda self: 1 << 30)
    assert not _auto_incore(x, "cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rff_m10_graph_and_tail_remain_feasible():
    torch.manual_seed(77)
    x = torch.randn(130, 5)
    y = torch.sign(torch.randn(130, 10)).clamp_min(-1)
    model = InexactJoker(
        x, y, torch.float32, KeLaplace(0.2), SquaredHinge(2.0),
        n_features=256, opt_blksz=64, data_blksz=64, eval_blksz=64,
        device="cuda", incore=False, use_graph=True, compile_pcg=False,
        admm_max_iter=4, window=2, cg_steps=2, quiet=True,
    )
    model.fit(4, verbose_freq=0)
    lower, upper = model.criterion.box(model.y)
    violation = torch.maximum(lower - model.alpha, model.alpha - upper).clamp_min(0).max()
    assert violation.item() == 0.0
    assert torch.isfinite(model.alpha).all()
    assert torch.isfinite(model.beta).all()
    assert any(key[0:2] == (64, 10) for key in model.optim.graph_cache)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_out_of_core_validation_uses_streaming_blocks():
    torch.manual_seed(55)
    x = torch.randn(34, 4)
    y = torch.sign(torch.randn(34, 2)).clamp_min(-1)
    model = InexactJoker(
        x, y, torch.float32, KeLaplace(0.2), SquaredHinge(1.0),
        n_features=32, opt_blksz=8, data_blksz=8, eval_blksz=8,
        device="cuda", incore=False, use_graph=False, quiet=True,
    )
    validation_blocks = model._make_validation_blocks(x, y)
    assert validation_blocks[0].data_store.device.type == "cpu"
    model.fit(
        2, val_x=x, val_y=y, verbose_freq=1,
        metric=lambda prediction: {"metric_finite": float(torch.isfinite(prediction).all())},
    )
    assert len(model.fit_history) == 2
    assert all(item["metric_finite"] == "1" for item in model.fit_history)
    assert all(item["finite"] == 1 for item in model.fit_history)
    assert model._train_prefetcher is None
