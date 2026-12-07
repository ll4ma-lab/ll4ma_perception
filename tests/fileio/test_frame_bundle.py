import numpy as np
import pytest

from ll4ma_perception.fileio.frame_bundle import FrameBundle
from ll4ma_perception.structures import RigidTransform, StereoCalibration, StereoFrame


@pytest.fixture
def bundle(small_intrinsics):
    rng = np.random.default_rng(0)
    return FrameBundle(
        color=rng.integers(0, 256, (24, 32, 3)).astype(np.uint8),
        color_intrinsics=small_intrinsics,
        left=rng.integers(0, 256, (24, 32)).astype(np.uint8),
        right=rng.integers(0, 256, (24, 32)).astype(np.uint8),
        stereo=StereoCalibration(small_intrinsics, 0.05),
        color_from_left=RigidTransform(np.eye(3), [0.015, 0, 0]),
        depth=np.full((24, 32), 0.75, np.float32),
    )


def test_save_load_round_trip(tmp_path, bundle):
    loaded = FrameBundle.load(bundle.save(tmp_path / "b"))
    np.testing.assert_array_equal(loaded.color, bundle.color)
    np.testing.assert_array_equal(loaded.left, bundle.left)
    np.testing.assert_allclose(loaded.depth, bundle.depth)
    assert loaded.stereo == bundle.stereo and loaded.color_intrinsics == bundle.color_intrinsics
    assert loaded.color_from_left.allclose(bundle.color_from_left)


def test_without_sensor_depth(tmp_path, bundle):
    bundle.depth = None
    loaded = FrameBundle.load(bundle.save(tmp_path / "b"))
    assert loaded.depth is None
    with pytest.raises(ValueError):
        loaded.to_rgbd_frame()


def test_frames(bundle):
    stereo = bundle.to_stereo_frame()
    assert isinstance(stereo, StereoFrame) and stereo.has_color_camera
    assert bundle.to_rgbd_frame().depth.shape == (24, 32)
