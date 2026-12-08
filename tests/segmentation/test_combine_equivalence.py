import numpy as np
import pytest

import reference_impls as ref
from ll4ma_perception.segmentation import MaskCombiner
from ll4ma_perception.structures import InstanceMasks

pytest.importorskip("torch")


def random_masks(rng, n, h=40, w=50, sizes=(3, 15)):
    masks = np.zeros((n, h, w), bool)
    for k in range(n):
        top, left = rng.integers(0, h - 3), rng.integers(0, w - 3)
        masks[k, top : top + rng.integers(*sizes), left : left + rng.integers(*sizes)] = True
    return masks


@pytest.mark.parametrize("seed", range(12))
def test_matches_numpy_version(seed, device):
    rng = np.random.default_rng(seed)
    sam = InstanceMasks(random_masks(rng, rng.integers(0, 15)))
    quber = InstanceMasks(random_masks(rng, rng.integers(0, 8), sizes=(5, 25)))
    overlap = float(rng.choice([0.5, 0.3, 0.7]))
    combiner = MaskCombiner(overlap, device)
    np.testing.assert_array_equal(
        combiner.assign(sam, quber), ref.combine_assign(sam, quber, overlap)
    )
    np.testing.assert_array_equal(combiner(sam, quber).data, ref.combine(sam, quber, overlap).data)


def test_equal_areas_go_to_the_later_mask(device):
    """Ties in area: the numpy version paints in stable order, so the later mask wins."""
    quber = np.zeros((3, 10, 10), bool)
    quber[0, 0:4, 0:4] = True
    quber[1, 2:6, 2:6] = True  # same area as 0, overlapping it
    quber[2, 5:9, 5:9] = True
    got = MaskCombiner(device=device)(InstanceMasks.empty(10, 10), InstanceMasks(quber))
    expected = ref.combine(InstanceMasks.empty(10, 10), InstanceMasks(quber))
    np.testing.assert_array_equal(got.data, expected.data)
    assert got.data[1, 2, 2] and not got.data[0, 2, 2]
