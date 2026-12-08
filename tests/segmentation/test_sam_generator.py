"""GpuMaskGenerator gives exactly the masks of SAM's own automatic mask generators.

A fake predictor stands in for SAM 1's ``SamPredictor`` and SAM 2's ``SAM2ImagePredictor``, so
both generators see the same mask logits, and the test needs no GPU or weights.
"""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segment_anything")

from ll4ma_perception.config import SamConfig  # noqa: E402
from ll4ma_perception.segmentation.sam_generator import (  # noqa: E402
    GeneratorSettings,
    GpuMaskGenerator,
)
from ll4ma_perception.segmentation.sam_predictors import (  # noqa: E402
    Sam1PromptPredictor,
    Sam2PromptPredictor,
)

H, W = 48, 64

# 144 prompts in three batches of 64; cleanup of holes and islands under 10 pixels.
CONFIG = SamConfig(points_per_side=12, stability_score_thresh=0.9, min_mask_region_area=10)


def scene_labels() -> np.ndarray:
    labels = np.zeros((H, W), np.int64)
    labels[5:20, 4:24] = 1
    labels[10:12, 10:12] = 0  # a 4-pixel hole
    labels[25:45, 30:60] = 2
    labels[8:18, 34:56] = 3
    labels[2:5, 58:61] = 3  # a 9-pixel island
    labels[28:40, 6:20] = 4
    return labels


class FakeSamPredictor:
    """Both libraries' predictor APIs, with mask logits that depend only on the prompt point.

    Each point gets three candidates: the scene object under it, with noise (so stability and
    cleanup vary); a soft disc; and the object shifted by one pixel (a near duplicate for NMS).
    Predicted IoUs are pseudo-random per point.
    """

    def __init__(self) -> None:
        self.model = SimpleNamespace(mask_threshold=0.0)
        self.device = torch.device("cpu")
        self.transform = SimpleNamespace(apply_coords=self._normalize_numpy)  # SAM 1
        self._transforms = SimpleNamespace(transform_coords=self._normalize_torch)  # SAM 2
        self.labels = scene_labels()
        self.size = None
        self.resets = 0

    def set_image(self, image):
        self.size = image.shape[:2]

    def reset_image(self):
        self.size = None
        self.resets += 1

    reset_predictor = reset_image

    def _normalize_numpy(self, coords, original_size):
        assert tuple(original_size) == self.size
        return coords / np.array([original_size[1], original_size[0]])

    def _normalize_torch(self, coords, normalize, orig_hw):
        assert normalize and tuple(orig_hw) == self.size
        return coords / torch.tensor([orig_hw[1], orig_hw[0]], dtype=coords.dtype)

    def predict_torch(self, point_coords, point_labels, multimask_output, return_logits):
        assert multimask_output and return_logits and (point_labels == 1).all()
        h, w = self.size
        pixels = point_coords[:, 0].double() * torch.tensor([w, h], dtype=torch.float64)
        logits, ious = zip(*(self._candidates(x, y) for x, y in pixels.tolist()), strict=True)
        masks = torch.stack(logits)
        return masks, torch.stack(ious), masks[:, :, ::4, ::4]

    _predict = predict_torch

    def _candidates(self, x: float, y: float):
        rng = np.random.default_rng([round(x * 16), round(y * 16)])
        obj = self.labels == self.labels[int(y), int(x)]
        noisy = np.where(obj, 4.0, -4.0) + rng.normal(0.0, rng.choice([0.3, 2.0]), obj.shape)
        yy, xx = np.mgrid[:H, :W]
        disc = (rng.uniform(3, 10) - np.hypot(xx - x, yy - y)) * rng.choice([0.5, 8.0])
        shifted = np.where(np.roll(obj, 1, axis=1), 6.0, -6.0)
        logits = torch.as_tensor(np.stack([noisy, disc, shifted]), dtype=torch.float32)
        return logits, torch.as_tensor(rng.uniform(0.8, 1.0, 3), dtype=torch.float32)


def stack(records) -> np.ndarray:
    return np.stack([r["segmentation"] for r in records]) if records else np.zeros((0, H, W), bool)


def sam1_reference(cfg: SamConfig) -> np.ndarray:
    from segment_anything import SamAutomaticMaskGenerator

    model = SimpleNamespace(image_encoder=SimpleNamespace(img_size=1024))
    generator = SamAutomaticMaskGenerator(model, **generator_kwargs(cfg))
    generator.predictor = FakeSamPredictor()
    return stack(generator.generate(np.zeros((H, W, 3), np.uint8)))


def sam2_reference(cfg: SamConfig) -> np.ndarray:
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    generator = SAM2AutomaticMaskGenerator(
        SimpleNamespace(image_size=1024), **generator_kwargs(cfg)
    )
    generator.predictor = FakeSamPredictor()
    return stack(generator.generate(np.zeros((H, W, 3), np.uint8)))


def generator_kwargs(cfg: SamConfig) -> dict:
    return dict(
        points_per_side=cfg.points_per_side,
        pred_iou_thresh=cfg.pred_iou_thresh,
        stability_score_thresh=cfg.stability_score_thresh,
        box_nms_thresh=cfg.box_nms_thresh,
        min_mask_region_area=cfg.min_mask_region_area,
        output_mode="binary_mask",
    )


def ours(adapter, cfg: SamConfig, cleanup: bool) -> np.ndarray:
    generator = GpuMaskGenerator.from_sam_config(adapter(FakeSamPredictor()), cfg, cleanup)
    return generator.generate_masks(np.zeros((H, W, 3), np.uint8))


def test_matches_sam1_generator_with_its_small_region_cleanup():
    expected = sam1_reference(CONFIG)
    got = ours(Sam1PromptPredictor, CONFIG, cleanup=True)
    assert 3 < len(expected) < 3 * CONFIG.points_per_side**2 // 4  # the filters did something
    np.testing.assert_array_equal(got, expected)


def test_cleanup_changes_this_scene():
    with_cleanup = ours(Sam1PromptPredictor, CONFIG, cleanup=True)
    without = ours(Sam1PromptPredictor, CONFIG, cleanup=False)
    assert with_cleanup.shape != without.shape or (with_cleanup != without).any()


def test_matches_sam2_generator():
    pytest.importorskip("sam2")
    expected = sam2_reference(CONFIG)
    got = ours(Sam2PromptPredictor, CONFIG, cleanup=False)
    assert len(expected) > 3
    np.testing.assert_array_equal(got, expected)


def test_no_masks_pass_the_filters():
    cfg = SamConfig(points_per_side=4, pred_iou_thresh=1.0, min_mask_region_area=10)
    got = ours(Sam1PromptPredictor, cfg, cleanup=True)
    assert got.shape == (0, H, W) and got.dtype == bool
    np.testing.assert_array_equal(got, sam1_reference(cfg))


def test_output_is_c_contiguous_bool():
    got = ours(Sam1PromptPredictor, CONFIG, cleanup=True)
    assert got.dtype == bool and got.flags.c_contiguous


def test_generate_gives_sam_style_records():
    generator = GpuMaskGenerator(Sam1PromptPredictor(FakeSamPredictor()), GeneratorSettings(8))
    image = np.zeros((H, W, 3), np.uint8)
    records = generator.generate(image)
    np.testing.assert_array_equal(stack(records), generator.generate_masks(image))


def test_predictor_is_reset_even_on_error():
    fake = FakeSamPredictor()

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    fake.predict_torch = fail
    generator = GpuMaskGenerator(Sam1PromptPredictor(fake), GeneratorSettings(4))
    with pytest.raises(RuntimeError):
        generator.generate_masks(np.zeros((H, W, 3), np.uint8))
    assert fake.resets == 1 and fake.size is None


def test_from_sam_config_skips_cleanup_when_disabled():
    cfg = SamConfig(min_mask_region_area=0)
    generator = GpuMaskGenerator.from_sam_config(Sam1PromptPredictor(FakeSamPredictor()), cfg, True)
    assert generator.cleaner is None
    generator = GpuMaskGenerator.from_sam_config(
        Sam1PromptPredictor(FakeSamPredictor()), CONFIG, small_region_cleanup=False
    )
    assert generator.cleaner is None
