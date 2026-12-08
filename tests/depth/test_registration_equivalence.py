"""The torch DepthRegistrar gives the numpy version's depth, to the bit."""

import numpy as np
import pytest

import reference_impls as ref
from ll4ma_perception.depth import DepthRegistrar
from ll4ma_perception.structures import CameraIntrinsics, RigidTransform

pytest.importorskip("torch")
SOURCE = CameraIntrinsics(fx=383.7, fy=383.7, cx=318.9, cy=241.2, width=320, height=240)


def rotation(rng, max_angle=0.1):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(-max_angle, max_angle)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def scene(rng, camera):
    depth = rng.uniform(0.3, 2.0, (camera.height, camera.width)).astype(np.float32)
    depth[rng.random(depth.shape) < 0.2] = 0  # invalid pixels
    depth[0, :5] = np.nan
    return depth


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("hole_fill_px", [0, 1, 2])
def test_matches_numpy_version(seed, hole_fill_px, device):
    rng = np.random.default_rng(seed)
    target = CameraIntrinsics(fx=605.1, fy=604.8, cx=322.4, cy=239.9, width=320, height=240)
    if seed % 2:
        target = target.resized(400, 300)
    transform = RigidTransform(rotation(rng), rng.uniform(-0.06, 0.06, 3))
    depth = scene(rng, SOURCE)
    got = DepthRegistrar(hole_fill_px, device)(depth, SOURCE, target, transform)
    expected = ref.register_depth(depth, SOURCE, target, transform, hole_fill_px)
    assert got.dtype == expected.dtype == np.float32
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("hole_fill_px", [1, 3])
def test_fill_holes_matches_opencv_version(hole_fill_px, device):
    rng = np.random.default_rng(7)
    depth = rng.uniform(0.3, 2.0, (40, 50)).astype(np.float32)
    depth[rng.random(depth.shape) < 0.6] = 0
    depth[:, :4] = 0  # holes at the border
    got = DepthRegistrar(hole_fill_px, device).fill_holes(depth)
    np.testing.assert_array_equal(got, ref.fill_holes(depth, hole_fill_px))
