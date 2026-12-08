import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segment_anything")

from ll4ma_perception.segmentation.sam_cleanup import SmallRegionCleaner  # noqa: E402


def square(h=20, w=20, y=4, x=4, size=8) -> np.ndarray:
    mask = np.zeros((h, w), bool)
    mask[y : y + size, x : x + size] = True
    return mask


def noisy_masks(n=12, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    masks = np.stack([square(30, 30, *rng.integers(0, 15, 2), size=12) for _ in range(n)])
    return masks ^ (rng.random(masks.shape) < 0.03)  # specks and pinholes


def sam_postprocess(masks: np.ndarray, min_area: int, nms_thresh: float) -> np.ndarray:
    """SAM 1's own ``postprocess_small_regions``, the oracle."""
    from segment_anything import SamAutomaticMaskGenerator
    from segment_anything.utils.amg import MaskData, mask_to_rle_pytorch, rle_to_mask

    tensor = torch.as_tensor(masks)
    data = MaskData(rles=mask_to_rle_pytorch(tensor), boxes=torch.zeros(len(masks), 4))
    data = SamAutomaticMaskGenerator.postprocess_small_regions(data, min_area, nms_thresh)
    return np.stack([rle_to_mask(rle) for rle in data["rles"]])


def test_matches_sam_postprocess_small_regions():
    masks = noisy_masks()
    got = SmallRegionCleaner(5, 0.7)(torch.as_tensor(masks)).numpy()
    np.testing.assert_array_equal(got, sam_postprocess(masks, 5, 0.7))


def test_fills_holes_removes_islands_and_prefers_clean_masks():
    clean = square()
    speckled = clean.copy()
    speckled[17, 17] = True  # island
    holed = square(y=10, x=10, size=9)
    holed[13, 13] = False  # hole
    got = SmallRegionCleaner(4, 0.7)(torch.as_tensor(np.stack([speckled, clean, holed]))).numpy()
    # The speckled mask cleans to a duplicate of ``clean``, which NMS keeps as the unchanged one.
    np.testing.assert_array_equal(got, [clean, square(y=10, x=10, size=9)])


def test_threads_match_one_thread():
    masks = torch.as_tensor(noisy_masks(seed=1))
    one = SmallRegionCleaner(5, 0.7, threads=1)(masks)
    many = SmallRegionCleaner(5, 0.7, threads=4)(masks)
    assert torch.equal(one, many)


def test_empty_input():
    got = SmallRegionCleaner(5, 0.7)(torch.zeros((0, 6, 8), dtype=torch.bool))
    assert got.shape == (0, 6, 8)
