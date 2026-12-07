import numpy as np
import pytest

from ll4ma_perception.structures import (
    CameraIntrinsics,
    RGBDFrame,
    RigidTransform,
    StereoCalibration,
    StereoFrame,
)


@pytest.fixture
def stereo_calibration(small_intrinsics):
    return StereoCalibration(small_intrinsics, baseline=0.05)


class TestRGBDFrame:
    def test_valid_frame(self, small_intrinsics):
        frame = RGBDFrame(np.zeros((24, 32, 3), np.uint8), np.ones((24, 32)), small_intrinsics)
        assert frame.depth.dtype == np.float32
        assert (frame.width, frame.height) == (32, 24)

    def test_rejects_non_rgb(self, small_intrinsics):
        with pytest.raises(ValueError, match="RGB"):
            RGBDFrame(np.zeros((24, 32), np.uint8), np.ones((24, 32)), small_intrinsics)
        with pytest.raises(ValueError, match="RGB"):
            RGBDFrame(np.zeros((24, 32, 3), np.float32), np.ones((24, 32)), small_intrinsics)

    def test_rejects_mismatched_depth(self, small_intrinsics):
        with pytest.raises(ValueError, match="depth"):
            RGBDFrame(np.zeros((24, 32, 3), np.uint8), np.ones((20, 32)), small_intrinsics)

    def test_rejects_wrong_intrinsics_size(self):
        other = CameraIntrinsics(100, 100, 10, 10, 64, 48)
        with pytest.raises(ValueError, match="intrinsics"):
            RGBDFrame(np.zeros((24, 32, 3), np.uint8), np.ones((24, 32)), other)


class TestStereoCalibration:
    def test_rejects_non_positive_baseline(self, small_intrinsics):
        with pytest.raises(ValueError):
            StereoCalibration(small_intrinsics, 0.0)


class TestStereoFrame:
    def test_ir_pair_without_colour(self, stereo_calibration):
        ir = np.zeros((24, 32), np.uint8)
        frame = StereoFrame(ir, ir, stereo_calibration)
        assert not frame.has_color_camera
        assert frame.left_as_rgb().shape == (24, 32, 3)

    def test_with_colour_camera(self, stereo_calibration, small_intrinsics):
        ir = np.zeros((24, 32), np.uint8)
        frame = StereoFrame(
            ir,
            ir,
            stereo_calibration,
            np.zeros((24, 32, 3), np.uint8),
            small_intrinsics,
            RigidTransform.identity(),
        )
        assert frame.has_color_camera

    def test_colour_parts_must_come_together(self, stereo_calibration):
        ir = np.zeros((24, 32), np.uint8)
        with pytest.raises(ValueError, match="together"):
            StereoFrame(ir, ir, stereo_calibration, color=np.zeros((24, 32, 3), np.uint8))

    def test_rejects_mismatched_pair(self, stereo_calibration):
        with pytest.raises(ValueError):
            StereoFrame(
                np.zeros((24, 32), np.uint8), np.zeros((24, 31), np.uint8), stereo_calibration
            )

    def test_colour_left_image_passes_through(self, stereo_calibration):
        left = np.zeros((24, 32, 3), np.uint8)
        assert StereoFrame(left, left, stereo_calibration).left_as_rgb() is left
