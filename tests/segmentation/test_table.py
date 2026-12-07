import numpy as np
import pytest

from ll4ma_perception.segmentation import TableFilter
from ll4ma_perception.structures import InstanceMasks


def test_keeps_objects_on_table(make_square):
    table = np.zeros((10, 10), bool)
    table[5:] = True
    on = make_square(10, 10, 6, 0, 3)
    half = np.zeros((10, 10), bool)
    half[4:6, 5] = True  # exactly 50% on the table: kept
    off = make_square(10, 10, 0, 0, 3)
    kept = TableFilter(0.5)(InstanceMasks(np.stack([on, half, off])), table)
    assert len(kept) == 2


def test_shape_mismatch_and_empty():
    with pytest.raises(ValueError):
        TableFilter()(InstanceMasks.empty(4, 4), np.ones((5, 5)))
    assert len(TableFilter()(InstanceMasks.empty(4, 4), np.ones((4, 4)))) == 0
