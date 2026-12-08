"""Mask proposals from SAM 2.1 in automatic mode (needs the ``sam2`` extra)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config.schema import SamConfig
from ..structures.masks import InstanceMasks
from .base import MaskProposer
from .sam1 import MaskGenerator, generate_instance_masks, to_color_order


class Sam2Proposer(MaskProposer):
    """Wraps an automatic mask generator: ours (:class:`GpuMaskGenerator`) or SAM 2's own."""

    def __init__(self, generator: MaskGenerator, color_order: str = "rgb") -> None:
        self.generator = generator
        self.color_order = color_order

    @classmethod
    def from_config(cls, cfg: SamConfig, weights: Path, device: str) -> Sam2Proposer:
        from sam2.build_sam import build_sam2

        from .torch_speedups import speed_up_sam

        model = build_sam2(cfg.sam2_config_path, str(weights), device=device)
        # Compiling SAM 2.1's Hiera encoder gained at most 5 ms, for a long compile.
        encoder, decoder = model.image_encoder, model.sam_mask_decoder
        speed_up_sam(encoder, decoder, cfg, device, compile_encoder=False)
        return cls(build_sam2_generator(model, cfg), cfg.color_order)

    def propose(self, rgb: np.ndarray) -> InstanceMasks:
        import torch

        image = to_color_order(rgb, self.color_order)
        with torch.inference_mode():
            return generate_instance_masks(self.generator, image)


def build_sam2_generator(model: Any, cfg: SamConfig) -> MaskGenerator:
    """``cfg.mask_generator``: ``"gpu"`` for ours, ``"sam"`` for ``SAM2AutomaticMaskGenerator``.

    SAM 2's generator has no small-region cleanup step, so ours runs none either.
    """
    if cfg.mask_generator == "gpu":
        from .sam_generator import GpuMaskGenerator
        from .sam_predictors import Sam2PromptPredictor

        return GpuMaskGenerator.from_sam_config(
            Sam2PromptPredictor.from_model(model), cfg, small_region_cleanup=False
        )
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    return SAM2AutomaticMaskGenerator(
        model,
        points_per_side=cfg.points_per_side,
        pred_iou_thresh=cfg.pred_iou_thresh,
        stability_score_thresh=cfg.stability_score_thresh,
        box_nms_thresh=cfg.box_nms_thresh,
        min_mask_region_area=cfg.min_mask_region_area,
        output_mode="binary_mask",
    )
