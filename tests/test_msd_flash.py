from pathlib import Path

import numpy as np
import pytest
import torch

from kernels.flash import FlashDotKernelBackend
from kernels.kernel import make_kernel
from static_config import DATA_DIR


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def msd_slice():
    path = Path(DATA_DIR) / "YP-MSD/msd_train.npz"
    if not path.exists():
        pytest.skip("MSD data unavailable")
    raw = np.load(path)["X"]
    normalized = (raw[:256] - raw.mean(axis=0)) / (raw.std(axis=0) + np.finfo(raw.dtype).eps)
    return torch.from_numpy(normalized).float().cuda()


@pytest.mark.parametrize("name,order", [("rbf", 0), ("matern", 0), ("student", 0), ("arccos", 0), ("arccos", 1)])
def test_msd_flash_bf16_matches_fp64(msd_slice, name, order):
    torch.manual_seed(44)
    values = torch.randn(256, 2, device="cuda")
    gamma = 1 / 180
    backend = FlashDotKernelBackend(
        make_kernel(name, gamma=gamma, order=order),
        storage_dtype=torch.bfloat16,
        block_size=64,
        n_target=2,
    )
    actual = backend.kernel_matvec(msd_slice[:64], msd_slice, values)
    reference = make_kernel(name, gamma=gamma, order=order)
    golden = reference(msd_slice[:64].double(), msd_slice.double()) @ values.double()
    rel = torch.linalg.vector_norm(actual.double() - golden) / torch.linalg.vector_norm(golden)
    assert rel.item() < 1e-2, (name, rel.item())
    assert torch.isfinite(actual).all()


def test_msd_matern_tf32_and_laplace(msd_slice):
    torch.manual_seed(45)
    values = torch.randn(256, 1, device="cuda")
    gamma = 1 / 180
    x = msd_slice[:64]
    golden_matern = make_kernel("matern", gamma=gamma)(x.double(), msd_slice.double()) @ values.double()
    backend = FlashDotKernelBackend(
        make_kernel("matern", gamma=gamma), storage_dtype=torch.float32, allow_tf32=True
    )
    actual = backend.kernel_matvec(x, msd_slice, values)
    rel = torch.linalg.vector_norm(actual.double() - golden_matern) / torch.linalg.vector_norm(golden_matern)
    assert rel.item() < 1e-2
    laplace = make_kernel("lap", gamma=gamma)
    actual = laplace.kernel_matvec(x, msd_slice, values)
    golden = laplace(x.double(), msd_slice.double()) @ values.double()
    rel = torch.linalg.vector_norm(actual.double() - golden) / torch.linalg.vector_norm(golden)
    assert rel.item() < 1e-5
