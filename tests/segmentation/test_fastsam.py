from types import SimpleNamespace

import numpy as np
import pytest

from ll4ma_perception.config import SamConfig
from ll4ma_perception.segmentation.fastsam import FastSamProposer, masks_to_numpy, predict_kwargs


class FakeMasks:
    """Like ultralytics' ``Masks``: ``len()`` and dense ``data``."""

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)


class FakeFastSam:
    """Records what ``predict`` got and returns ``masks`` like an ultralytics ``Results``."""

    def __init__(self, masks):
        self.masks, self.calls = masks, []

    def predict(self, source, **kwargs):
        self.calls.append((source, kwargs))
        return [SimpleNamespace(masks=self.masks)]


@pytest.fixture
def rgb():
    image = np.zeros((6, 8, 3), np.uint8)
    image[..., 0] = 255  # pure red
    return image


def test_passes_bgr_and_kwargs(rgb):
    model = FakeFastSam(None)
    FastSamProposer(model, {"imgsz": 640}).propose(rgb)
    source, kwargs = model.calls[0]
    assert source[0, 0, 2] == 255 and source.flags.c_contiguous  # red moved to the last channel
    assert kwargs == {"imgsz": 640}


def test_masks_keep_order_as_bool(rgb):
    torch = pytest.importorskip("torch")
    data = torch.zeros((2, 6, 8), dtype=torch.uint8)
    data[0, :2] = 1
    data[1, 3:] = 1
    masks = FastSamProposer(FakeFastSam(FakeMasks(data))).propose(rgb)
    assert masks.data.dtype == bool and masks.data.flags.c_contiguous
    np.testing.assert_array_equal(masks.data, data.numpy() > 0)


def test_no_masks_gives_empty(rgb):
    for none in (None, FakeMasks(np.zeros((0, 6, 8), bool))):
        masks = FastSamProposer(FakeFastSam(none)).propose(rgb)
        assert len(masks) == 0 and (masks.height, masks.width) == (6, 8)


def test_wrong_mask_size_raises(rgb):
    data = np.ones((1, 3, 4), bool)
    with pytest.raises(RuntimeError, match="expected"):
        FastSamProposer(FakeFastSam(FakeMasks(data))).propose(rgb)


def test_masks_to_numpy_accepts_arrays_and_tensors():
    floats = np.array([[[0.0, 1.0]]], np.float32)
    np.testing.assert_array_equal(masks_to_numpy(floats), [[[False, True]]])
    torch = pytest.importorskip("torch")
    np.testing.assert_array_equal(
        masks_to_numpy(torch.tensor([[[True, False]]])), [[[True, False]]]
    )


def test_predict_kwargs():
    cfg = SamConfig(backend="fastsam", fastsam_imgsz=640, fastsam_conf=0.3, fastsam_iou=0.7)
    kwargs = predict_kwargs(cfg, "cuda")
    assert kwargs["retina_masks"] is True and kwargs["verbose"] is False  # masks at the input size
    assert (kwargs["imgsz"], kwargs["conf"], kwargs["iou"]) == (640, 0.3, 0.7)
    assert kwargs["device"] == "cuda" and kwargs["quantize"] == 16
    assert predict_kwargs(SamConfig(precision="fp32"), "cuda")["quantize"] is None
    assert predict_kwargs(SamConfig(), "cpu")["quantize"] is None  # fp16 only on CUDA
    assert "compile" not in kwargs  # ultralytics' compiled FastSAM returned no masks
