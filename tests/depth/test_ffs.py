import numpy as np
import pytest

from ll4ma_perception.depth.ffs import FoundationStereoEstimator, to_three_channels
from ll4ma_perception.structures import CameraIntrinsics, StereoCalibration, StereoFrame

torch = pytest.importorskip("torch")
pytest.importorskip("fast_foundation_stereo")


class FakeFFS:
    """Returns a constant disparity; records the (padded) input shape."""

    def __init__(self, disparity: float = 10.0):
        self.disparity, self.shapes, self.hierarchical_calls = disparity, [], 0

    def forward(self, left, right, iters, test_mode, optimize_build_volume):
        assert test_mode and left.shape == right.shape and left.dtype == torch.float32
        self.shapes.append(tuple(left.shape))
        return torch.full((1, 1, *left.shape[2:]), self.disparity)

    def run_hierachical(self, left, right, iters, test_mode, small_ratio):
        self.hierarchical_calls += 1
        return self.forward(left, right, iters, test_mode, "pytorch1")


@pytest.fixture
def frame():
    intrinsics = CameraIntrinsics(fx=200.0, fy=200.0, cx=50.0, cy=30.0, width=100, height=60)
    ir = np.full((60, 100), 128, np.uint8)
    return StereoFrame(ir, ir, StereoCalibration(intrinsics, baseline=0.05))


def test_three_channels():
    assert to_three_channels(np.zeros((2, 3), np.uint8)).shape == (2, 3, 3)
    assert to_three_channels(np.zeros((2, 3, 4), np.uint8)).shape == (2, 3, 3)


def test_pads_to_multiple_of_32_and_unpads(frame):
    model = FakeFFS()
    disp = FoundationStereoEstimator(model, device="cpu").disparity(frame.left, frame.right)
    assert model.shapes[0][2] % 32 == 0 and model.shapes[0][3] % 32 == 0
    assert model.shapes[0][1] == 3
    assert disp.shape == (60, 100)


def test_depth_from_disparity(frame):
    depth = FoundationStereoEstimator(FakeFFS(10.0), device="cpu").estimate(frame)
    assert depth.shape == (60, 100)
    np.testing.assert_allclose(depth[:, 20:], 200 * 0.05 / 10)  # left columns are invisible
    assert (depth[:, :10] == 0).all()


def test_scale_keeps_metric_depth(frame):
    # at half resolution a true 10 px disparity is 5 px, and fx is halved too
    depth = FoundationStereoEstimator(FakeFFS(5.0), device="cpu", scale=0.5).estimate(frame)
    assert depth.shape == (60, 100)
    np.testing.assert_allclose(depth[:, 40:], 200 * 0.05 / 10, rtol=1e-5)


def test_hierarchical_path(frame):
    model = FakeFFS()
    FoundationStereoEstimator(model, device="cpu", hierarchical=True).estimate(frame)
    assert model.hierarchical_calls == 1


def test_rejects_bad_scale():
    with pytest.raises(ValueError):
        FoundationStereoEstimator(FakeFFS(), scale=1.5)
