import pytest
import torch

from kernels.flash import FlashDotKernelBackend
from kernels.kernel import make_kernel

from test_kernels_reference import _reference


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("name,order", [("rbf", 0), ("matern", 0), ("student", 0), ("arccos", 0), ("arccos", 1)])
@pytest.mark.parametrize("storage,tf32,rtol", [(torch.bfloat16, True, 0.04), (torch.float32, True, 0.004), (torch.float32, False, 2e-6)])
def test_flash_matvec_fp64_reference(name, order, storage, tf32, rtol):
    torch.manual_seed(11)
    n, rows, d = 137, 67, 90
    x = torch.randn(rows, d, device="cuda", dtype=torch.float32)
    z = torch.randn(n, d, device="cuda", dtype=torch.float32)
    x[0] = 0
    z[0] = 0
    v = torch.randn(n, 3, device="cuda", dtype=torch.float32)
    backend = FlashDotKernelBackend(
        make_kernel(name, gamma=0.013, order=order),
        device=x.device,
        storage_dtype=storage,
        allow_tf32=tf32,
        block_size=rows,
        n_target=3,
    )
    backend.d = d
    backend.d_pad = 96
    backend._dummy = torch.zeros(1, device=x.device)
    actual = backend.kernel_matvec(x, z, v)
    golden = _reference(name, x.double(), z.double(), gamma=0.013, order=order) @ v.double()
    rel = torch.linalg.vector_norm(actual - golden.float()) / torch.linalg.vector_norm(golden).clamp_min(1e-30)
    assert rel.item() < rtol, (name, order, storage, tf32, rel.item())
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("name,order", [("rbf", 0), ("matern", 0), ("student", 0), ("arccos", 0), ("arccos", 1)])
def test_flash_kernel_entries_and_block_directions(name, order):
    torch.manual_seed(12)
    n, d, b = 256, 90, 64
    x = torch.randn(n, d, device="cuda") / 4
    x[0] = 0
    backend = FlashDotKernelBackend(
        make_kernel(name, gamma=0.02, order=order),
        device=x.device,
        storage_dtype=torch.float32,
        allow_tf32=False,
        block_size=b,
        n_target=n,
    ).init_training(x)
    actual = backend.block_cross(0, b, torch.eye(n, device="cuda"))
    expected = _reference(name, x[:b].double(), x.double(), gamma=0.02, order=order).float()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert torch.isfinite(actual).all()
    if name != "arccos" or order == 0:
        assert actual.max().item() <= 1.0
    delta = torch.randn(b, 1, device="cuda")
    state = backend.block_update(0, b, delta)
    state_ref = _reference(name, x.double(), x[:b].double(), gamma=0.02, order=order) @ delta.double()
    torch.testing.assert_close(state, state_ref.float(), rtol=2e-5, atol=2e-5)
    block = backend.dense_block(0, b)
    torch.testing.assert_close(block, expected[:, :b], rtol=2e-6, atol=2e-6)


def test_precision_switch_reuses_training_data():
    torch.manual_seed(13)
    x = torch.randn(128, 90, device="cuda")
    backend = FlashDotKernelBackend(
        make_kernel("rbf", gamma=0.01), device=x.device, block_size=32
    ).init_training(x)
    backend.prepare_precision_switch()
    backend.switch_precision(torch.float32, allow_tf32=True)
    assert backend.x_dev.dtype == torch.float32
    assert backend.x_dev.data_ptr() == backend.x_dev_fp32.data_ptr()
    actual = backend.block_update(0, 32, torch.randn(32, 1, device="cuda"))
    assert actual.shape == (128, 1)
    assert torch.isfinite(actual).all()
