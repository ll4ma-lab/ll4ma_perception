import numpy as np
import pytest

from ll4ma_perception.preprocessing import ImageResizer
from ll4ma_perception.segmentation import (
    ForegroundSegmenter,
    InstanceSegmenter,
    MaskProposer,
    MaskRefiner,
    RefinementOutput,
)
from ll4ma_perception.structures import InstanceMasks


class FakeProposer(MaskProposer):
    def __init__(self, masks):
        self.masks, self.seen = masks, []

    def propose(self, rgb):
        self.seen.append(rgb)
        return self.masks


class FakeForeground(ForegroundSegmenter):
    def __init__(self, fg):
        self.fg, self.seen = fg, []

    def segment(self, rgb, depth_u8):
        self.seen.append((rgb, depth_u8))
        return self.fg


class FakeRefiner(MaskRefiner):
    """Returns the union of the initial masks as one object (QuBER grouping SAM parts)."""

    def __init__(self):
        self.seen = []

    def refine(self, rgb, depth_u8, initial):
        self.seen.append(initial)
        merged = initial.union()[None] if len(initial) else np.zeros((0, *depth_u8.shape[:2]), bool)
        return RefinementOutput(InstanceMasks(merged), np.zeros(depth_u8.shape[:2], np.uint8))


@pytest.fixture
def stages():
    h, w = 48, 64
    part_a = np.zeros((h, w), bool)
    part_a[10:20, 10:20] = True
    part_b = np.zeros((h, w), bool)
    part_b[10:20, 20:30] = True
    background = np.zeros((h, w), bool)
    background[30:, :] = True
    fg = part_a | part_b
    proposals = InstanceMasks(np.stack([part_a, part_b, background]))
    return FakeProposer(proposals), FakeForeground(fg), FakeRefiner()


def make_segmenter(stages):
    proposer, foreground, refiner = stages
    return InstanceSegmenter(proposer, foreground, refiner, resizer=ImageResizer(64, 48))


def test_runs_stages_in_order_and_filters_background(stages):
    rgb = np.zeros((96, 128, 3), np.uint8)
    depth = np.full((96, 128), 0.8, np.float32)
    out = make_segmenter(stages).segment(rgb, depth)
    proposer, foreground, refiner = stages
    assert proposer.seen[0].shape == (48, 64, 3)  # working resolution
    assert foreground.seen[0][1].shape == (48, 64, 3) and foreground.seen[0][1].dtype == np.uint8
    assert len(refiner.seen[0]) == 2  # the background proposal was filtered out
    assert len(out.masks) == 1
    assert (out.masks.height, out.masks.width) == (96, 128)  # back at input resolution
    assert out.masks[0].sum() == 4 * 200


def test_debug_holds_intermediates(stages):
    out = make_segmenter(stages).segment(np.zeros((48, 64, 3), np.uint8), np.ones((48, 64)))
    for key in (
        "rgb",
        "depth_u8",
        "proposals",
        "foreground",
        "initial_masks",
        "refined_masks",
        "boundary_errors",
        "combined_masks",
    ):
        assert key in out.debug


def test_preprocess_matches_normalizer_and_inpainter(stages):
    seg = make_segmenter(stages)
    depth = np.full((48, 64), 0.875, np.float32)
    depth[0, 0] = 0.0  # invalid -> inpainted
    rgb_w, depth_u8 = seg.preprocess(np.zeros((48, 64, 3), np.uint8), depth)
    assert depth_u8.shape == (48, 64, 3) and depth_u8[5, 5, 0] == 127
    assert depth_u8[0, 0, 0] > 0


def test_table_mask_filters_objects(stages):
    table = np.zeros((48, 64), bool)
    table[40:] = True  # the object is not on the table
    out = make_segmenter(stages).segment(np.zeros((48, 64, 3), np.uint8), np.ones((48, 64)), table)
    assert len(out.masks) == 0


def test_rejects_mismatched_inputs(stages):
    with pytest.raises(ValueError):
        make_segmenter(stages).segment(np.zeros((48, 64, 3), np.uint8), np.ones((40, 64)))


def test_no_proposals(stages):
    _, foreground, refiner = stages
    seg = InstanceSegmenter(
        FakeProposer(InstanceMasks.empty(48, 64)), foreground, refiner, resizer=ImageResizer(64, 48)
    )
    out = seg.segment(np.zeros((48, 64, 3), np.uint8), np.ones((48, 64)))
    assert len(out.masks) == 0


@pytest.mark.parametrize("ready", [True, False])
def test_precomputed_proposals_skip_the_proposer(stages, ready):
    from concurrent.futures import Future

    rgb = np.zeros((48, 64, 3), np.uint8)
    depth = np.full((48, 64), 0.8, np.float32)
    expected = make_segmenter(stages).segment(rgb, depth).masks
    proposer = stages[0]
    proposals = make_segmenter(stages).propose(rgb)
    if not ready:
        future = Future()
        future.set_result(proposals)
        proposals = future
    proposer.seen.clear()
    out = make_segmenter(stages).segment(rgb, depth, proposals=proposals)
    assert proposer.seen == []
    np.testing.assert_array_equal(out.masks.data, expected.data)


def test_propose_sees_the_working_resolution_image(stages):
    segmenter = InstanceSegmenter(*stages, resizer=ImageResizer(32, 24))
    segmenter.propose(np.zeros((48, 64, 3), np.uint8))
    assert stages[0].seen[0].shape == (24, 32, 3)
