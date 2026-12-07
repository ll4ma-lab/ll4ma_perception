import numpy as np

from ll4ma_perception.preprocessing import ImageResizer
from ll4ma_perception.structures import InstanceMasks


def test_color_resize_to_working_size():
    out = ImageResizer(64, 48).color(np.zeros((100, 200, 3), np.uint8))
    assert out.shape == (48, 64, 3)


def test_noop_when_already_working_size():
    image = np.zeros((48, 64, 3), np.uint8)
    resizer = ImageResizer(64, 48)
    assert resizer.color(image) is image and resizer.nearest(image) is image


def test_nearest_keeps_values():
    image = np.zeros((10, 10), np.uint8)
    image[:5] = 7
    out = ImageResizer(20, 20).nearest(image)
    assert set(np.unique(out)) == {0, 7}


def test_masks_round_trip():
    resizer = ImageResizer(64, 48)
    masks = InstanceMasks(np.ones((2, 96, 128), bool))
    working = resizer.masks_to_working(masks)
    assert (working.height, working.width) == (48, 64)
    assert resizer.masks_to(working, 128, 96).data.shape == (2, 96, 128)
