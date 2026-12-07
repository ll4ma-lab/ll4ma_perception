from types import SimpleNamespace

import numpy as np
import pytest

from ll4ma_perception.cameras.rs_convert import (
    baseline_from_rs,
    intrinsics_from_rs,
    transform_from_rs,
)


def test_intrinsics():
    intr = SimpleNamespace(fx=600.0, fy=601.0, ppx=320.5, ppy=240.5, width=640, height=480)
    out = intrinsics_from_rs(intr)
    assert (out.fx, out.fy, out.cx, out.cy, out.size) == (600.0, 601.0, 320.5, 240.5, (640, 480))


def test_transform_reads_column_major_rotation():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # 90 deg about z
    extr = SimpleNamespace(rotation=rotation.T.reshape(-1).tolist(), translation=[0.015, 0, 0])
    T = transform_from_rs(extr)
    np.testing.assert_allclose(T.rotation, rotation)
    np.testing.assert_allclose(T.apply(np.array([[1.0, 0, 0]])), [[0.015, 1, 0]])


def test_baseline_is_positive():
    assert baseline_from_rs(SimpleNamespace(translation=[-0.0501, 0, 0])) == pytest.approx(0.0501)
