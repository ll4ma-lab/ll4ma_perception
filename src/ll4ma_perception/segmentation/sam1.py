"""Mask proposals from the original Segment Anything (ViT-H) in automatic mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..config.schema import SamConfig
from ..structures.masks import InstanceMasks
from .base import MaskProposer


class MaskGenerator(Protocol):
    def generate(self, image: np.ndarray) -> list[dict[str, Any]]: ...


def masks_from_generator_output(
    records: list[dict[str, Any]], height: int, width: int
) -> InstanceMasks:
    """Stack the ``segmentation`` of each record, keeping the generator's order."""
    return InstanceMasks.from_list([r["segmentation"] for r in records], height, width)


def to_color_order(rgb: np.ndarray, color_order: str) -> np.ndarray:
    """Reorder channels for SAM; ``"bgr"`` reproduces the reference pipeline's quirk."""
    if color_order == "bgr":
        return np.ascontiguousarray(rgb[:, :, ::-1])
    if color_order == "rgb":
        return rgb
    raise ValueError(f"color_order must be 'bgr' or 'rgb', got {color_order!r}")


class Sam1Proposer(MaskProposer):
    """Wraps a ``segment_anything.SamAutomaticMaskGenerator`` (or any object with ``generate``)."""

    def __init__(self, generator: MaskGenerator, color_order: str = "bgr") -> None:
        to_color_order(np.zeros((1, 1, 3), np.uint8), color_order)  # validate early
        self.generator = generator
        self.color_order = color_order

    @classmethod
    def from_config(cls, cfg: SamConfig, weights: Path, device: str) -> Sam1Proposer:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

        sam = sam_model_registry[cfg.sam1_model_type](checkpoint=str(weights)).to(device)
        generator = SamAutomaticMaskGenerator(
            sam,
            points_per_side=cfg.points_per_side,
            pred_iou_thresh=cfg.pred_iou_thresh,
            stability_score_thresh=cfg.stability_score_thresh,
            box_nms_thresh=cfg.box_nms_thresh,
            min_mask_region_area=cfg.min_mask_region_area,
            output_mode="binary_mask",
        )
        return cls(generator, cfg.color_order)

    def propose(self, rgb: np.ndarray) -> InstanceMasks:
        records = self.generator.generate(to_color_order(rgb, self.color_order))
        return masks_from_generator_output(records, *rgb.shape[:2])
