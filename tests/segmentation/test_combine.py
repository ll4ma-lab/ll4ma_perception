import numpy as np
import pytest

from ll4ma_perception.segmentation import MaskCombiner
from ll4ma_perception.structures import InstanceMasks


def reference_combine(sam_masks, quber_masks, min_overlap=0.5):
    """quber_plus_sam/quber_service.py:combine_masks, verbatim apart from H, W (the oracle)."""
    if len(quber_masks) == 0:
        return quber_masks
    H, W = quber_masks.shape[1:]
    combined = np.zeros_like(quber_masks)
    if len(sam_masks):
        S = sam_masks.reshape(len(sam_masks), -1).astype(np.float32)
        Q = quber_masks.reshape(len(quber_masks), -1).astype(np.float32)
        inter = S @ Q.T
        sam_inside = inter / np.maximum(S.sum(1)[:, None], 1)
        quber_covered = inter / np.maximum(Q.sum(1)[None, :], 1)
        for i, j in enumerate(inter.argmax(1)):
            if sam_inside[i, j] >= min_overlap or quber_covered[i, j] >= min_overlap:
                combined[j] |= sam_masks[i]
    for j in range(len(quber_masks)):
        if not combined[j].any():
            combined[j] = quber_masks[j]
    labels = np.zeros((H, W), dtype=np.int32)
    for j in np.argsort(-combined.sum((1, 2))):
        labels[combined[j]] = j + 1
    return np.stack([labels == j + 1 for j in range(len(combined))])


def stack(*masks):
    return InstanceMasks(np.stack(masks))


def test_sam_parts_merge_into_one_object(make_square):
    # QuBER sees one object; SAM split it into left and right halves with sharper edges.
    quber = make_square(20, 20, 4, 4, 10)
    left = np.zeros((20, 20), bool)
    left[5:13, 5:9] = True
    right = np.zeros((20, 20), bool)
    right[5:13, 9:13] = True
    out = MaskCombiner()(stack(left, right), stack(quber))
    assert len(out) == 1
    np.testing.assert_array_equal(out[0], left | right)


def test_unmatched_quber_object_keeps_its_mask(make_square):
    quber_a, quber_b = make_square(20, 20, 0, 0, 5), make_square(20, 20, 10, 10, 5)
    sam = make_square(20, 20, 0, 0, 4)
    out = MaskCombiner()(stack(sam), stack(quber_a, quber_b))
    np.testing.assert_array_equal(out[0], sam)
    np.testing.assert_array_equal(out[1], quber_b)


def test_low_overlap_sam_mask_is_ignored(make_square):
    quber = make_square(20, 20, 0, 0, 10)
    sam = make_square(20, 20, 8, 8, 10)  # 4 of 100 px inside: 4% / 4%
    np.testing.assert_array_equal(MaskCombiner()(stack(sam), stack(quber))[0], quber)


def test_overlaps_go_to_the_smaller_object(make_square):
    big, small = make_square(20, 20, 0, 0, 10), make_square(20, 20, 2, 2, 3)
    out = MaskCombiner()(InstanceMasks.empty(20, 20), stack(big, small))
    assert out.is_disjoint()
    assert out[1].sum() == 9 and out[0].sum() == 100 - 9


def test_objects_swallowed_completely_are_dropped(make_square):
    small = make_square(20, 20, 2, 2, 3)
    out = MaskCombiner()(InstanceMasks.empty(20, 20), stack(small, small))
    assert len(out) == 1


def test_no_quber_objects():
    out = MaskCombiner()(InstanceMasks(np.ones((1, 4, 4), bool)), InstanceMasks.empty(4, 4))
    assert len(out) == 0


def test_assign(make_square):
    quber = stack(make_square(20, 20, 0, 0, 5), make_square(20, 20, 10, 10, 5))
    sam = stack(make_square(20, 20, 11, 11, 3), make_square(20, 20, 0, 15, 3))
    np.testing.assert_array_equal(MaskCombiner().assign(sam, quber), [1, -1])
    assert MaskCombiner().assign(InstanceMasks.empty(20, 20), quber).shape == (0,)


@pytest.mark.parametrize("seed", range(10))
def test_matches_reference_on_random_masks(seed):
    rng = np.random.default_rng(seed)

    def random_boxes(n):
        masks = np.zeros((n, 40, 50), bool)
        for k in range(n):
            top, left = rng.integers(0, 30), rng.integers(0, 40)
            masks[k, top : top + rng.integers(3, 15), left : left + rng.integers(3, 15)] = True
        return masks

    sam, quber = random_boxes(rng.integers(0, 8)), random_boxes(rng.integers(1, 6))
    expected = reference_combine(sam, quber)
    expected = expected[expected.reshape(len(expected), -1).any(axis=1)]  # we also drop empties
    out = MaskCombiner()(InstanceMasks(sam), InstanceMasks(quber))
    np.testing.assert_array_equal(out.data, expected)
