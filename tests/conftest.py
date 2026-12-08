"""Shared fixtures: synthetic scenes and stub models, so unit tests need no GPU or weights.

Markers: ``gpu`` tests are skipped without CUDA; ``weights`` tests call ``require_weights``.
"""

from __future__ import annotations

import numpy as np
import pytest

from ll4ma_perception.structures import CameraIntrinsics, InstanceMasks
from ll4ma_perception.weights import WeightStore


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def pytest_collection_modifyitems(config, items):
    if _cuda_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request) -> str:
    """Torch stages are tested on the CPU and, with a GPU, on CUDA, where rounding can differ."""
    return request.param


@pytest.fixture
def require_weights():
    """Call with weight names; skips the test unless they are already on disk."""

    def check(*names: str) -> WeightStore:
        store = WeightStore()
        missing = [n for n in names if not store.available(n)]
        if missing:
            pytest.skip(
                f"weights not downloaded: {missing} (run `ll4ma-perception weights download`)"
            )
        return store

    return check


@pytest.fixture
def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(fx=500.0, fy=500.0, cx=319.5, cy=239.5, width=640, height=480)


@pytest.fixture
def small_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(fx=100.0, fy=100.0, cx=15.5, cy=11.5, width=32, height=24)


@pytest.fixture
def scene():
    """640x480 scene: a table at 0.8 m with two boxes at 0.6 m and 0.7 m (RGB, depth, masks)."""
    height, width = 480, 640
    rgb = np.full((height, width, 3), 90, dtype=np.uint8)
    depth = np.full((height, width), 0.8, dtype=np.float32)
    box_a = np.zeros((height, width), bool)
    box_a[100:200, 100:220] = True
    box_b = np.zeros((height, width), bool)
    box_b[250:400, 350:500] = True
    rgb[box_a] = (200, 30, 30)
    rgb[box_b] = (30, 30, 200)
    depth[box_a] = 0.6
    depth[box_b] = 0.7
    return rgb, depth, InstanceMasks(np.stack([box_a, box_b]))


def square_mask(height: int, width: int, top: int, left: int, size: int) -> np.ndarray:
    mask = np.zeros((height, width), bool)
    mask[top : top + size, left : left + size] = True
    return mask


@pytest.fixture
def make_square():
    return square_mask
