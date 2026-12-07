import numpy as np
import pytest

from ll4ma_perception.depth import DisparityConverter


def test_depth_formula():
    disparity = np.full((2, 100), 20.0, np.float32)
    depth = DisparityConverter()(disparity, fx=400.0, baseline=0.05)
    assert depth.dtype == np.float32
    np.testing.assert_allclose(depth[:, 50:], 1.0)  # 400 * 0.05 / 20


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_invalid_disparity_gives_zero(bad):
    disparity = np.full((1, 100), bad, np.float32)
    assert (DisparityConverter()(disparity, 400.0, 0.05) == 0).all()


def test_invisible_pixels_removed_only_when_asked():
    disparity = np.full((1, 10), 5.0, np.float32)  # u - 5 < 0 for u < 5
    assert (DisparityConverter(True)(disparity, 1, 1)[0, :5] == 0).all()
    assert (DisparityConverter(True)(disparity, 1, 1)[0, 5:] > 0).all()
    assert (DisparityConverter(False)(disparity, 1, 1) > 0).all()
