from pathlib import Path

import numpy as np
import torch

from task.task import Cifar5M


class _FakeNpz(dict):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_cifar_chunked_loading_matches_reference(monkeypatch):
    rng = np.random.default_rng(19)
    parts = {
        i: {
            "X": rng.integers(0, 256, size=(3, 32, 32, 3), dtype=np.uint8),
            "Y": np.arange(i * 3, i * 3 + 3, dtype=np.int64) % 10,
        }
        for i in range(5)
    }

    def fake_load(path):
        index = int(Path(path).stem.rsplit("part", 1)[1])
        return _FakeNpz(parts[index])

    monkeypatch.setattr(np, "load", fake_load)
    task = Cifar5M()
    expected_train = torch.from_numpy(np.concatenate([parts[i]["X"] for i in range(4)])).view(-1, 3072).float()
    expected_test = torch.from_numpy(parts[4]["X"]).view(-1, 3072).float()
    mean = expected_train.mean(axis=0)
    std = expected_train.std(axis=0)
    expected_train = (expected_train - mean) / std
    expected_test = (expected_test - mean) / std
    torch.testing.assert_close(task.X_train, expected_train)
    torch.testing.assert_close(task.X_test, expected_test)
    assert task.X_train.dtype == torch.float32
    assert task.X_train.shape == (12, 3072)
    assert task.X_test.shape == (3, 3072)
    assert task.y_train.shape == (12, 10)
    assert task.y_test.shape == (3, 10)
    assert set(task.prep_timing) == {"load_convert_s", "standardize_s", "target_transform_s"}
