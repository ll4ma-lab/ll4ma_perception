import numpy as np
import pytest

from ll4ma_perception.fileio import calibration as calib
from ll4ma_perception.structures import RigidTransform, StereoCalibration


def test_intrinsics_round_trip(tmp_path, intrinsics):
    calib.save_intrinsics(tmp_path / "k.yaml", intrinsics)
    assert calib.load_intrinsics(tmp_path / "k.yaml") == intrinsics


def test_intrinsics_from_matrix_form(intrinsics):
    data = {"K": intrinsics.K.tolist(), "width": 640, "height": 480}
    assert calib.intrinsics_from_dict(data) == intrinsics


def test_transform_and_stereo_round_trip(intrinsics):
    T = RigidTransform(np.eye(3), [0.015, 0, 0])
    assert calib.transform_from_dict(calib.transform_to_dict(T)).allclose(T)
    stereo = StereoCalibration(intrinsics, 0.05)
    assert calib.stereo_from_dict(calib.stereo_to_dict(stereo)) == stereo


def test_ffs_k_txt(tmp_path):
    (tmp_path / "K.txt").write_text("700 0 320 0 700 240 0 0 1\n0.063\n")
    stereo = calib.load_ffs_k_txt(tmp_path / "K.txt", 640, 480)
    assert stereo.intrinsics.fx == 700 and stereo.intrinsics.cy == 240
    assert stereo.baseline == pytest.approx(0.063)
