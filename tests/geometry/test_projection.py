import numpy as np
import pytest

from ll4ma_perception.geometry import backproject_pixels, depth_to_xyz_map, project_points


def test_principal_point_is_on_axis(intrinsics):
    pts = backproject_pixels(np.array([319.5]), np.array([239.5]), np.array([2.0]), intrinsics)
    np.testing.assert_allclose(pts, [[0, 0, 2.0]])


def test_known_pixel(intrinsics):
    pts = backproject_pixels(np.array([419.5]), np.array([139.5]), np.array([1.0]), intrinsics)
    np.testing.assert_allclose(pts, [[0.2, -0.2, 1.0]], atol=1e-6)


def test_project_inverts_backproject(intrinsics):
    rng = np.random.default_rng(0)
    u, v = rng.uniform(0, 640, 50), rng.uniform(0, 480, 50)
    pts = backproject_pixels(u, v, rng.uniform(0.3, 3, 50), intrinsics)
    u2, v2 = project_points(pts, intrinsics)
    np.testing.assert_allclose(u2, u, atol=1e-3)
    np.testing.assert_allclose(v2, v, atol=1e-3)


def test_xyz_map_zeroes_invalid(small_intrinsics):
    depth = np.ones((24, 32), np.float32)
    depth[0, 0] = 0
    xyz = depth_to_xyz_map(depth, small_intrinsics)
    assert xyz.shape == (24, 32, 3) and xyz.dtype == np.float32
    assert (xyz[0, 0] == 0).all() and xyz[5, 5, 2] == pytest.approx(1.0)
