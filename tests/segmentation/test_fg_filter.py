import numpy as np

from ll4ma_perception.segmentation import ForegroundFilter
from ll4ma_perception.structures import InstanceMasks


def test_keeps_masks_mostly_on_foreground(make_square):
    fg = np.zeros((10, 10), bool)
    fg[:, :5] = True
    inside = make_square(10, 10, 0, 0, 4)  # 100% foreground
    outside = make_square(10, 10, 0, 6, 4)  # 0%
    kept = ForegroundFilter(0.3)(InstanceMasks(np.stack([inside, outside])), fg)
    assert len(kept) == 1 and kept[0][0, 0]


def test_threshold_is_strict(make_square):
    fg = np.zeros((10, 10), bool)
    fg[:, :3] = True
    mask = np.zeros((10, 10), bool)
    mask[0, :10] = True  # exactly 30% on foreground
    assert len(ForegroundFilter(0.3)(InstanceMasks(mask[None]), fg)) == 0
    assert len(ForegroundFilter(0.29)(InstanceMasks(mask[None]), fg)) == 1


def test_drops_empty_masks_and_handles_none():
    fg = np.ones((4, 4), bool)
    assert len(ForegroundFilter()(InstanceMasks(np.zeros((1, 4, 4), bool)), fg)) == 0
    assert len(ForegroundFilter()(InstanceMasks.empty(4, 4), fg)) == 0
    assert ForegroundFilter().fractions(InstanceMasks.empty(4, 4), fg).shape == (0,)
