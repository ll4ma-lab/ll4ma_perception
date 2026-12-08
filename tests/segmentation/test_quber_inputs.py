"""QuberInputBuilder gives exactly the inputs QuBER's own ``predict`` gives its model."""

import numpy as np
import pytest

from ll4ma_perception.segmentation.quber import QuberRefiner
from ll4ma_perception.segmentation.quber_inputs import QuberInputBuilder
from ll4ma_perception.structures import InstanceMasks

torch = pytest.importorskip("torch")


def quber_gaussian(sigma: int = 10) -> np.ndarray:
    """``QuBERPredictor.__init__``'s heatmap kernel."""
    size = 6 * sigma + 3
    x = np.arange(0, size, 1, float)
    y = x[:, np.newaxis]
    x0, y0 = 3 * sigma + 1, 3 * sigma + 1
    return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))


class CapturingModel:
    def __init__(self):
        self.inputs = None

    def __call__(self, batched_inputs):
        (self.inputs,) = batched_inputs
        return [{"captured": True}]


def quber_predictor(rgb_on=True, depth_on=True):
    """QuBER's real predictor class, without loading a model: its ``predict`` is the oracle."""
    predict = pytest.importorskip("quber.predictor")
    predictor = predict.QuBERPredictor.__new__(predict.QuBERPredictor)
    predictor.sigma, predictor.g = 10, quber_gaussian(10)
    predictor.rgb_on, predictor.depth_on = rgb_on, depth_on
    predictor.model = CapturingModel()
    return predictor


def random_scene(seed, height, width, n):
    rng = np.random.default_rng(seed)
    bgr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    depth = rng.integers(0, 256, (height, width, 1), dtype=np.uint8).repeat(3, axis=2)
    masks = np.zeros((n, height, width), bool)
    for k in range(n):
        top, left = rng.integers(0, height - 2), rng.integers(0, width - 2)
        masks[k, top : top + rng.integers(1, height), left : left + rng.integers(1, width)] = True
        masks[k] &= rng.random((height, width)) < 0.9  # ragged, so centres are not on the grid
    if n > 2:
        masks[1] = False  # an empty mask: QuBER skips it
    return bgr, depth, masks


def expected_inputs(predictor, bgr, depth, masks):
    predictor.predict(bgr, depth, masks.astype(np.uint8) * 255)
    return predictor.model.inputs


@pytest.mark.parametrize(
    ("seed", "height", "width", "n"),
    [(0, 48, 64, 6), (1, 120, 160, 12), (2, 120, 160, 1), (3, 90, 70, 0), (4, 200, 150, 30)],
)
def test_matches_quber_predict(seed, height, width, n, device):
    predictor = quber_predictor()
    bgr, depth, masks = random_scene(seed, height, width, n)
    expected = expected_inputs(predictor, bgr, depth, masks)
    got = QuberInputBuilder.from_predictor(predictor, device)(bgr, depth, InstanceMasks(masks))
    assert (got["height"], got["width"]) == (expected["height"], expected["width"])
    assert got["image"].dtype == expected["image"].dtype == torch.uint8
    assert torch.equal(got["image"].cpu(), expected["image"])
    assert got["initial_pred_offset"].dtype == torch.float32
    assert torch.equal(got["initial_pred_offset"].cpu(), expected["initial_pred_offset"])


def test_centres_halfway_between_pixels_round_to_even(device):
    """Mask centres at x.5 round as numpy does (half to even), moving the heatmap peak."""
    predictor = quber_predictor()
    bgr, depth, _ = random_scene(0, 80, 80, 0)
    masks = np.zeros((2, 80, 80), bool)
    masks[0, 10:12, 20:22] = True  # centre (10.5, 20.5) -> (10, 20)
    masks[1, 41:43, 51:53] = True  # centre (41.5, 51.5) -> (42, 52)
    expected = expected_inputs(predictor, bgr, depth, masks)
    got = QuberInputBuilder.from_predictor(predictor, device)(bgr, depth, InstanceMasks(masks))
    assert torch.equal(got["initial_pred_offset"].cpu(), expected["initial_pred_offset"])


@pytest.mark.parametrize(("rgb_on", "depth_on"), [(True, False), (False, True)])
def test_single_modality_images(rgb_on, depth_on, device):
    predictor = quber_predictor(rgb_on, depth_on)
    bgr, depth, masks = random_scene(5, 30, 40, 3)
    expected = expected_inputs(predictor, bgr, depth, masks)
    got = QuberInputBuilder.from_predictor(predictor, device)(bgr, depth, InstanceMasks(masks))
    assert torch.equal(got["image"].cpu(), expected["image"])


def test_refiner_passes_built_inputs_to_the_model(device):
    predictor = quber_predictor()
    pred_masks = torch.zeros((1, 30, 40), dtype=torch.bool)
    predictor.model = lambda batched: [{"instances": _Instances(pred_masks)}]
    refiner = QuberRefiner(predictor, QuberInputBuilder.from_predictor(predictor, device))
    rgb, depth, masks = random_scene(6, 30, 40, 2)
    out = refiner.refine(rgb, depth, InstanceMasks(masks))
    assert out.masks.data.shape == (1, 30, 40)


class _Instances:
    def __init__(self, pred_masks):
        self.pred_masks = pred_masks
