"""Mask refinement with QuBER: regroups rough masks into one mask per object using RGB-D."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..structures.masks import InstanceMasks
from .base import MaskRefiner, RefinementOutput


class QuberPredictorLike(Protocol):
    def predict(
        self, rgb_img: np.ndarray, depth_img: np.ndarray, perturbed_masks: np.ndarray
    ) -> list[dict[str, Any]]: ...


def refinement_from_output(output: dict[str, Any], height: int, width: int) -> RefinementOutput:
    """Convert one QuBER output dict (detectron2 ``Instances`` etc.) to numpy."""
    if "instances" in output:
        masks = InstanceMasks(output["instances"].pred_masks.detach().cpu().numpy())
    else:
        masks = InstanceMasks.empty(height, width)
    boundary = output.get("eee_boundary")
    if boundary is not None:
        boundary = boundary.argmax(dim=0).cpu().numpy().astype(np.uint8)
    return RefinementOutput(masks=masks, boundary_errors=boundary)


class QuberRefiner(MaskRefiner):
    """Wraps ``quber.predictor.QuBERPredictor`` (BGR + normalized depth + uint8 masks in)."""

    def __init__(self, predictor: QuberPredictorLike) -> None:
        self.predictor = predictor

    @classmethod
    def from_weights(
        cls, weights: Path, device: str, config_file: str | Path | None = None
    ) -> QuberRefiner:
        import quber
        from quber.predictor import QuBERPredictor

        config_file = config_file or quber.default_config_path()
        predictor = QuBERPredictor(config_file, weights_file=weights, device=device, verbose=False)
        return cls(predictor)

    def refine(
        self, rgb: np.ndarray, depth_u8: np.ndarray, initial: InstanceMasks
    ) -> RefinementOutput:
        import torch

        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        masks_u8 = initial.data.astype(np.uint8) * 255
        with torch.no_grad():
            output = self.predictor.predict(bgr, depth_u8, masks_u8)[0]
        return refinement_from_output(output, *rgb.shape[:2])
