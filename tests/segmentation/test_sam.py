from types import SimpleNamespace

import numpy as np
import pytest

from ll4ma_perception.segmentation.sam1 import (
    Sam1Proposer,
    masks_from_generator_output,
    to_color_order,
)
from ll4ma_perception.segmentation.sam2 import Sam2Proposer


class RecordingGenerator:
    def __init__(self, masks):
        self.masks, self.images = masks, []

    def generate(self, image):
        self.images.append(image)
        return [{"segmentation": m, "area": int(m.sum())} for m in self.masks]


@pytest.fixture
def rgb():
    image = np.zeros((6, 8, 3), np.uint8)
    image[..., 0] = 255  # pure red
    return image


def test_color_order():
    rgb = np.arange(3, dtype=np.uint8).reshape(1, 1, 3)
    assert to_color_order(rgb, "rgb") is rgb
    np.testing.assert_array_equal(to_color_order(rgb, "bgr")[0, 0], [2, 1, 0])
    with pytest.raises(ValueError):
        to_color_order(rgb, "hsv")


def test_masks_keep_generator_order():
    a, b = np.zeros((4, 4), bool), np.ones((4, 4), bool)
    masks = masks_from_generator_output([{"segmentation": a}, {"segmentation": b}], 4, 4)
    np.testing.assert_array_equal(masks.data, [a, b])
    assert len(masks_from_generator_output([], 4, 4)) == 0


def test_sam1_passes_bgr_by_default(rgb):
    generator = RecordingGenerator([np.ones((6, 8), bool)])
    masks = Sam1Proposer(generator).propose(rgb)
    assert generator.images[0][0, 0, 2] == 255  # red moved to the last channel
    assert len(masks) == 1 and masks.data.dtype == bool


def test_sam1_rgb_order(rgb):
    generator = RecordingGenerator([])
    masks = Sam1Proposer(generator, color_order="rgb").propose(rgb)
    assert generator.images[0][0, 0, 0] == 255
    assert len(masks) == 0 and (masks.height, masks.width) == (6, 8)


def test_sam1_rejects_bad_order():
    with pytest.raises(ValueError):
        Sam1Proposer(RecordingGenerator([]), color_order="bgrx")


def test_sam2_uses_rgb_by_default(rgb):
    pytest.importorskip("torch")
    generator = RecordingGenerator([np.ones((6, 8), bool)])
    assert len(Sam2Proposer(generator).propose(rgb)) == 1
    assert generator.images[0][0, 0, 0] == 255


class ArrayGenerator:
    """Has ``generate_masks``, like GpuMaskGenerator: the proposers must use it."""

    def __init__(self, masks):
        self.masks = masks

    def generate(self, image):
        raise AssertionError("generate_masks should be used")

    def generate_masks(self, image):
        return self.masks


def test_proposers_use_generate_masks_when_available(rgb):
    pytest.importorskip("torch")
    masks = np.ones((2, 6, 8), bool)
    np.testing.assert_array_equal(Sam1Proposer(ArrayGenerator(masks)).propose(rgb).data, masks)
    np.testing.assert_array_equal(Sam2Proposer(ArrayGenerator(masks)).propose(rgb).data, masks)


def test_sam1_generator_choice():
    pytest.importorskip("segment_anything")
    from segment_anything import SamAutomaticMaskGenerator

    from ll4ma_perception.config import SamConfig
    from ll4ma_perception.segmentation.sam1 import build_sam1_generator
    from ll4ma_perception.segmentation.sam_generator import GpuMaskGenerator

    sam = SimpleNamespace(image_encoder=SimpleNamespace(img_size=1024), mask_threshold=0.0)
    gpu = build_sam1_generator(sam, SamConfig(mask_generator="gpu"))
    assert isinstance(gpu, GpuMaskGenerator) and gpu.cleaner is not None
    own = build_sam1_generator(sam, SamConfig(mask_generator="sam", points_per_side=8))
    assert isinstance(own, SamAutomaticMaskGenerator) and len(own.point_grids[0]) == 64


def test_sam2_generator_choice():
    pytest.importorskip("sam2")
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    from ll4ma_perception.config import SamConfig
    from ll4ma_perception.segmentation.sam2 import build_sam2_generator
    from ll4ma_perception.segmentation.sam_generator import GpuMaskGenerator

    model = SimpleNamespace(image_size=1024)
    gpu = build_sam2_generator(model, SamConfig(mask_generator="gpu"))
    assert isinstance(gpu, GpuMaskGenerator) and gpu.cleaner is None  # SAM 2 has no cleanup
    assert gpu.predictor.predictor._transforms.max_hole_area == 0
    own = build_sam2_generator(model, SamConfig(mask_generator="sam"))
    assert isinstance(own, SAM2AutomaticMaskGenerator)
