import numpy as np
import pytest

from ll4ma_perception.structures import InstanceMasks


@pytest.fixture
def two_masks(make_square):
    return InstanceMasks(np.stack([make_square(20, 30, 2, 2, 5), make_square(20, 30, 10, 15, 4)]))


def test_shape_properties(two_masks):
    assert len(two_masks) == 2
    assert (two_masks.height, two_masks.width) == (20, 30)
    np.testing.assert_array_equal(two_masks.areas, [25, 16])


def test_rejects_2d_input():
    with pytest.raises(ValueError):
        InstanceMasks(np.zeros((5, 5)))


def test_empty_and_from_list():
    empty = InstanceMasks.empty(4, 6)
    assert len(empty) == 0 and empty.data.shape == (0, 4, 6)
    assert len(InstanceMasks.from_list([], 4, 6)) == 0
    assert len(InstanceMasks.from_list([np.ones((4, 6))], 4, 6)) == 1


def test_label_image_round_trip(two_masks):
    labels = two_masks.to_label_image()
    assert labels.dtype == np.uint16
    assert set(np.unique(labels)) == {0, 1, 2}
    np.testing.assert_array_equal(InstanceMasks.from_label_image(labels).data, two_masks.data)


def test_from_label_image_skips_missing_ids():
    labels = np.zeros((4, 4), int)
    labels[0, 0] = 3
    labels[1, 1] = 7
    masks = InstanceMasks.from_label_image(labels)
    assert len(masks) == 2 and masks[0][0, 0] and masks[1][1, 1]


def test_later_masks_win_in_label_image():
    masks = InstanceMasks(np.ones((2, 3, 3), bool))
    assert (masks.to_label_image() == 2).all()


def test_select_by_index_and_bool(two_masks):
    assert len(two_masks.select([1])) == 1
    np.testing.assert_array_equal(
        two_masks.select(np.array([False, True])).data, two_masks.data[1:]
    )
    assert len(two_masks.select([])) == 0


def test_drop_empty():
    masks = InstanceMasks(np.stack([np.zeros((3, 3), bool), np.ones((3, 3), bool)]))
    assert len(masks.drop_empty()) == 1


def test_resized_nearest(two_masks):
    big = two_masks.resized(60, 40)
    assert (big.height, big.width) == (40, 60)
    np.testing.assert_array_equal(big.areas, two_masks.areas * 4)
    assert big.data.dtype == bool


def test_union_and_disjoint(two_masks):
    assert two_masks.union().sum() == 41
    assert two_masks.is_disjoint()
    assert not InstanceMasks(np.ones((2, 3, 3), bool)).is_disjoint()
    assert InstanceMasks.empty(3, 3).union().shape == (3, 3)


def test_empty_stack_operations():
    empty = InstanceMasks.empty(4, 6)
    assert empty.areas.shape == (0,)
    assert len(empty.drop_empty()) == 0 and len(empty.resized(12, 8)) == 0
    assert empty.to_label_image().shape == (4, 6)


def test_stores_c_contiguous_bool():
    transposed = np.zeros((2, 4, 3), np.uint8).transpose(0, 2, 1)  # as SAM's generators give
    masks = InstanceMasks(transposed)
    assert masks.data.flags.c_contiguous and masks.data.dtype == bool
    contiguous = np.zeros((2, 3, 4), bool)
    assert InstanceMasks(contiguous).data is contiguous  # no copy when already fine
