import numpy as np
import pytest

from ll4ma_perception.structures import CameraIntrinsics, RigidTransform


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class TestCameraIntrinsics:
    def test_matrix_round_trip(self, intrinsics):
        again = CameraIntrinsics.from_matrix(intrinsics.K, intrinsics.width, intrinsics.height)
        assert again == intrinsics

    def test_matrix_layout(self, intrinsics):
        K = intrinsics.K
        assert K[0, 0] == intrinsics.fx and K[1, 1] == intrinsics.fy
        assert K[0, 2] == intrinsics.cx and K[1, 2] == intrinsics.cy and K[2, 2] == 1

    def test_size_is_width_height(self, intrinsics):
        assert intrinsics.size == (640, 480)

    def test_resized_halves_focal_and_uses_pixel_centres(self, intrinsics):
        half = intrinsics.resized(320, 240)
        assert half.fx == pytest.approx(250.0) and half.fy == pytest.approx(250.0)
        # centre of a 640-wide image (319.5) maps to the centre of a 320-wide image (159.5)
        assert half.cx == pytest.approx(159.5) and half.cy == pytest.approx(119.5)
        assert half.size == (320, 240)

    def test_rejects_bad_values(self):
        with pytest.raises(ValueError):
            CameraIntrinsics(0, 1, 0, 0, 10, 10)
        with pytest.raises(ValueError):
            CameraIntrinsics(1, 1, 0, 0, 0, 10)
        with pytest.raises(ValueError):
            CameraIntrinsics.from_matrix(np.eye(4), 10, 10)


class TestRigidTransform:
    def test_identity_leaves_points(self):
        pts = np.random.default_rng(0).normal(size=(5, 3))
        np.testing.assert_allclose(RigidTransform.identity().apply(pts), pts)

    def test_apply_rotates_then_translates(self):
        T = RigidTransform(rotation_z(np.pi / 2), [1, 0, 0])
        np.testing.assert_allclose(T.apply(np.array([[1.0, 0, 0]])), [[1, 1, 0]], atol=1e-12)

    def test_inverse_undoes(self):
        T = RigidTransform(rotation_z(0.3), [0.1, -0.2, 0.5])
        pts = np.random.default_rng(1).normal(size=(10, 3))
        np.testing.assert_allclose(T.inverse().apply(T.apply(pts)), pts, atol=1e-12)
        assert T.compose(T.inverse()).allclose(RigidTransform.identity())

    def test_compose_applies_right_first(self):
        a_from_b = RigidTransform(rotation_z(0.2), [1, 2, 3])
        b_from_c = RigidTransform(rotation_z(-0.7), [0, 1, 0])
        pts = np.random.default_rng(2).normal(size=(4, 3))
        expected = a_from_b.apply(b_from_c.apply(pts))
        np.testing.assert_allclose(a_from_b.compose(b_from_c).apply(pts), expected, atol=1e-12)

    def test_matrix_round_trip(self):
        T = RigidTransform(rotation_z(1.0), [3, 2, 1])
        assert RigidTransform.from_matrix(T.matrix).allclose(T)

    def test_apply_keeps_float32(self):
        pts = np.ones((3, 3), np.float32)
        assert RigidTransform.identity().apply(pts).dtype == np.float32

    def test_rejects_bad_shapes(self):
        with pytest.raises(ValueError):
            RigidTransform(np.eye(2), [0, 0, 0])
        with pytest.raises(ValueError):
            RigidTransform.from_matrix(np.eye(3))
