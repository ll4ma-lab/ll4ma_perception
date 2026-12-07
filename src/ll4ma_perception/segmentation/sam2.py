"""Mask proposals from SAM 2.1 in automatic mode (needs the ``sam2`` extra)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config.schema import SamConfig
from ..structures.masks import InstanceMasks
from .base import MaskProposer
from .sam1 import MaskGenerator, masks_from_generator_output, to_color_order


class Sam2Proposer(MaskProposer):
    """Wraps a ``sam2.automatic_mask_generator.SAM2AutomaticMaskGenerator``."""

    def __init__(self, generator: MaskGenerator, color_order: str = "rgb") -> None:
        self.generator = generator
        self.color_order = color_order

    @classmethod
    def from_config(cls, cfg: SamConfig, weights: Path, device: str) -> Sam2Proposer:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2

        model = build_sam2(cfg.sam2_config, str(weights), device=device)
        generator = SAM2AutomaticMaskGenerator(
            model,
            points_per_side=cfg.points_per_side,
            pred_iou_thresh=cfg.pred_iou_thresh,
            stability_score_thresh=cfg.stability_score_thresh,
            box_nms_thresh=cfg.box_nms_thresh,
            min_mask_region_area=cfg.min_mask_region_area,
            output_mode="binary_mask",
        )
        return cls(generator, cfg.color_order)

    def propose(self, rgb: np.ndarray) -> InstanceMasks:
        import torch

        image = to_color_order(rgb, self.color_order)
        with torch.inference_mode():
            records = self.generator.generate(image)
        return masks_from_generator_output(records, *rgb.shape[:2])
