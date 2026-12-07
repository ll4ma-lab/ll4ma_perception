import numpy as np
import pytest

from ll4ma_perception.depth import DepthRegistrar
from ll4ma_perception.structures import CameraIntrinsics, RigidTransform


@pytest.fixture
def camera():
    return CameraIntrinsics(fx=100.0, fy=100.0, cx=31.5, cy=23.5, width=64, height=48)


def test_identity_keeps_depth(camera):
    depth = np.random.default_rng(0).uniform(0.5, 1.0, (48, 64)).astype(np.float32)
    out = DepthRegistrar(hole_fill_px=0)(depth, camera, camera, RigidTransform.identity())
    np.testing.assert_allclose(out, depth, rtol=1e-6)


def test_translation_shifts_by_fx_t_over_z(camera):
    depth = np.zeros((48, 64), np.float32)
    depth[20, 30] = 1.0
    # target camera 0.05 m to the left of the source: points move +0.05 in x
    target_from_source = RigidTransform(np.eye(3), [0.05, 0, 0])
    out = DepthRegistrar(hole_fill_px=0)(depth, camera, camera, target_from_source)
    assert out[20, 35] == pytest.approx(1.0)  # 100 * 0.05 / 1.0 = 5 px
    assert out.sum() == pytest.approx(1.0)


def test_occlusion_keeps_nearest_surface(camera):
    depth = np.zeros((48, 64), np.float32)
    depth[20, 30] = 1.0  # moves 100 * 0.05 / 1.0 = 5 px -> u = 35
    depth[20, 33] = 2.5  # moves 100 * 0.05 / 2.5 = 2 px -> u = 35 as well, but farther
    target_from_source = RigidTransform(np.eye(3), [0.05, 0, 0])
    out = DepthRegistrar(hole_fill_px=0)(depth, camera, camera, target_from_source)
    assert out[20, 35] == pytest.approx(1.0)


def test_points_outside_view_or_behind_are_dropped(camera):
    depth = np.zeros((48, 64), np.float32)
    depth[20, 63] = 1.0
    out = DepthRegistrar(0)(depth, camera, camera, RigidTransform(np.eye(3), [0.5, 0, 0]))
    assert (out == 0).all()
    behind = RigidTransform(np.eye(3), [0, 0, -5.0])
    assert (DepthRegistrar(0)(depth, camera, camera, behind) == 0).all()


def test_different_target_resolution(camera):
    depth = np.full((48, 64), 1.0, np.float32)
    target = camera.resized(128, 96)
    out = DepthRegistrar(hole_fill_px=1)(depth, camera, target, RigidTransform.identity())
    assert out.shape == (96, 128)
    np.testing.assert_allclose(out[1:-1, 1:-1], 1.0)  # resampling gaps are filled


def test_hole_fill_takes_nearest_neighbour():
    depth = np.array([[0, 0, 0], [0, 0, 2.0], [0, 1.0, 0]], np.float32)
    filled = DepthRegistrar(hole_fill_px=1).fill_holes(depth)
    assert filled[1, 1] == 1.0  # min of its neighbours
    assert filled[1, 2] == 2.0  # valid pixels unchanged
    assert DepthRegistrar(0).fill_holes(depth) is depth
