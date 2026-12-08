import numpy as np
import pytest

import reference_impls as ref
from ll4ma_perception.segmentation import ForegroundFilter
from ll4ma_perception.structures import InstanceMasks

pytest.importorskip("torch")


def random_masks(rng, n, h=40, w=50):
    masks = np.zeros((n, h, w), bool)
    for k in range(n):
        top, left = rng.integers(0, h - 3), rng.integers(0, w - 3)
        masks[k, top : top + rng.integers(1, 20), left : left + rng.integers(1, 20)] = True
    return masks


@pytest.mark.parametrize("seed", range(8))
def test_matches_numpy_version(seed, device):
    rng = np.random.default_rng(seed)
    masks = InstanceMasks(random_masks(rng, rng.integers(0, 12)))
    foreground = rng.random((40, 50)) < rng.uniform(0.1, 0.9)
    threshold = float(rng.choice([0.3, 0.5, 1 / 3]))
    got = ForegroundFilter(threshold, device)(masks, foreground)
    np.testing.assert_array_equal(
        got.data, ref.foreground_filter(masks, foreground, threshold).data
    )


def test_fractions_on_device(device):
    masks = InstanceMasks(np.ones((1, 3, 3), bool))
    foreground = np.zeros((3, 3), bool)
    foreground[0] = True
    np.testing.assert_array_equal(
        ForegroundFilter(device=device).fractions(masks, foreground), [1 / 3]
    )
