from types import SimpleNamespace

import numpy as np
import pytest

from ll4ma_perception.segmentation.quber import QuberRefiner, refinement_from_output
from ll4ma_perception.structures import InstanceMasks

torch = pytest.importorskip("torch")


class RecordingPredictor:
    def __init__(self, output):
        self.output, self.calls = output, []

    def predict(self, rgb_img, depth_img, perturbed_masks):
        self.calls.append((rgb_img, depth_img, perturbed_masks))
        return [self.output]


def quber_output(masks: np.ndarray, with_boundary: bool = True) -> dict:
    output = {"instances": SimpleNamespace(pred_masks=torch.from_numpy(masks))}
    if with_boundary:
        logits = torch.zeros(4, *masks.shape[1:])
        logits[3] = 1.0  # every pixel "false negative"
        output["eee_boundary"] = logits
    return output


def test_inputs_are_bgr_and_uint8_masks():
    rgb = np.zeros((4, 5, 3), np.uint8)
    rgb[..., 0] = 200
    depth = np.ones((4, 5, 3), np.uint8)
    initial = InstanceMasks(np.ones((2, 4, 5), bool))
    predictor = RecordingPredictor(quber_output(np.ones((1, 4, 5), bool)))
    QuberRefiner(predictor).refine(rgb, depth, initial)
    bgr, depth_in, masks = predictor.calls[0]
    assert bgr[0, 0, 2] == 200 and bgr.flags.c_contiguous
    assert depth_in is depth
    assert masks.dtype == np.uint8 and masks.max() == 255 and masks.shape == (2, 4, 5)


def test_outputs_masks_and_boundary_errors():
    masks = np.zeros((2, 4, 5), bool)
    masks[0, :2] = True
    masks[1, 2:] = True
    out = QuberRefiner(RecordingPredictor(quber_output(masks))).refine(
        np.zeros((4, 5, 3), np.uint8), np.zeros((4, 5, 3), np.uint8), InstanceMasks.empty(4, 5)
    )
    np.testing.assert_array_equal(out.masks.data, masks)
    assert out.boundary_errors.dtype == np.uint8 and (out.boundary_errors == 3).all()


def test_no_instances_gives_empty_masks():
    out = refinement_from_output({}, 4, 5)
    assert len(out.masks) == 0 and (out.masks.height, out.masks.width) == (4, 5)
    assert out.boundary_errors is None


def test_boundary_is_optional():
    out = refinement_from_output(quber_output(np.ones((1, 2, 2), bool), with_boundary=False), 2, 2)
    assert out.boundary_errors is None and len(out.masks) == 1
