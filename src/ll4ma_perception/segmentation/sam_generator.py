"""SAM's automatic mask generation with the masks kept on the GPU (docs/speedups.md, items 5–6).

``SamAutomaticMaskGenerator`` and ``SAM2AutomaticMaskGenerator`` convert every batch of masks to
run-length encoding, one GPU sync per mask, then decode them on the CPU, twice. This does the
same steps on GPU tensors and copies the result to the CPU once. It gives the same masks in the
same order, for the settings this package uses (one crop layer: the whole image).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config.schema import SamConfig
from .sam_cleanup import SmallRegionCleaner
from .sam_predictors import PromptPredictor

CROP_NMS_THRESH = 0.7  # SAM's crop_nms_thresh default, also used by its small-region cleanup


@dataclass(frozen=True)
class GeneratorSettings:
    """The automatic mask generator's parameters (SAM's defaults where not configurable here)."""

    points_per_side: int = 32
    points_per_batch: int = 64
    pred_iou_thresh: float = 0.88
    stability_score_thresh: float = 0.95
    stability_score_offset: float = 1.0
    box_nms_thresh: float = 0.7

    @classmethod
    def from_sam_config(cls, cfg: SamConfig) -> GeneratorSettings:
        return cls(
            points_per_side=cfg.points_per_side,
            pred_iou_thresh=cfg.pred_iou_thresh,
            stability_score_thresh=cfg.stability_score_thresh,
            box_nms_thresh=cfg.box_nms_thresh,
        )


class GpuMaskGenerator:
    """Point grid -> SAM -> IoU and stability filters -> box NMS -> optional cleanup."""

    def __init__(
        self,
        predictor: PromptPredictor,
        settings: GeneratorSettings | None = None,
        cleaner: SmallRegionCleaner | None = None,
    ) -> None:
        from segment_anything.utils.amg import build_all_layer_point_grids

        self.predictor = predictor
        self.settings = settings or GeneratorSettings()
        self.cleaner = cleaner
        self.point_grid = build_all_layer_point_grids(self.settings.points_per_side, 0, 1)[0]

    @classmethod
    def from_sam_config(
        cls, predictor: PromptPredictor, cfg: SamConfig, small_region_cleanup: bool
    ) -> GpuMaskGenerator:
        """``small_region_cleanup``: True for SAM 1, whose generator has that step; SAM 2's not."""
        cleaner = None
        if small_region_cleanup and cfg.min_mask_region_area > 0:
            cleaner = SmallRegionCleaner(
                cfg.min_mask_region_area, max(cfg.box_nms_thresh, CROP_NMS_THRESH)
            )
        return cls(predictor, GeneratorSettings.from_sam_config(cfg), cleaner)

    def generate(self, image: np.ndarray) -> list[dict[str, Any]]:
        """SAM-style records (``segmentation`` only), for code expecting SAM's generators."""
        return [{"segmentation": mask} for mask in self.generate_masks(image)]

    def generate_masks(self, image: np.ndarray) -> np.ndarray:
        """(N, H, W) C-contiguous bool masks for an HxWx3 uint8 image, in SAM's output order."""
        import torch
        from torchvision.ops.boxes import batched_nms

        with torch.inference_mode():
            self.predictor.set_image(image)
            try:
                masks, iou_preds, boxes = self._predict_grid(*image.shape[:2])
            finally:
                self.predictor.reset()
            keep = batched_nms(
                boxes.float(),
                iou_preds,
                torch.zeros_like(boxes[:, 0]),
                iou_threshold=self.settings.box_nms_thresh,
            )
            masks = masks[keep]
            if self.cleaner is not None:
                masks = self.cleaner(masks)
            return np.ascontiguousarray(masks.cpu().numpy())

    def _predict_grid(self, height: int, width: int) -> tuple[Any, Any, Any]:
        """Kept masks, their predicted IoUs and boxes, over all batches of grid points."""
        import torch
        from segment_anything.utils.amg import batch_iterator

        points = self.point_grid * np.array([[width, height]])
        batches = batch_iterator(self.settings.points_per_batch, points)
        masks, iou_preds, boxes = zip(*(self._predict_batch(b) for (b,) in batches), strict=True)
        return torch.cat(masks), torch.cat(iou_preds), torch.cat(boxes)

    def _predict_batch(self, points: np.ndarray) -> tuple[Any, Any, Any]:
        from segment_anything.utils.amg import batched_mask_to_box, calculate_stability_score

        s = self.settings
        threshold = self.predictor.mask_threshold
        logits, iou_preds = self.predictor.predict(points)
        logits, iou_preds = logits.flatten(0, 1), iou_preds.flatten(0, 1)
        if s.pred_iou_thresh > 0.0:
            keep = iou_preds > s.pred_iou_thresh
            logits, iou_preds = logits[keep], iou_preds[keep]
        if s.stability_score_thresh > 0.0:
            stability = calculate_stability_score(logits, threshold, s.stability_score_offset)
            keep = stability >= s.stability_score_thresh
            logits, iou_preds = logits[keep], iou_preds[keep]
        masks = logits > threshold
        # SAM also drops boxes touching a crop edge that is not an image edge; with the whole
        # image as the only crop there are none, so that filter is a no-op and is skipped.
        return masks, iou_preds, batched_mask_to_box(masks)
