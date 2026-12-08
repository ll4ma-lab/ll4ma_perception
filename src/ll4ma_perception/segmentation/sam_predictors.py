"""One interface over SAM 1's and SAM 2's point-prompt predictors, for :class:`GpuMaskGenerator`.

Each adapter prompts its model exactly as that library's automatic mask generator does in
``_process_batch``, so the masks and scores are the same.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class PromptPredictor(Protocol):
    """Predicts three candidate masks per point prompt on the current image."""

    mask_threshold: float

    @property
    def device(self) -> Any: ...

    def set_image(self, image: np.ndarray) -> None: ...

    def predict(self, points: np.ndarray) -> tuple[Any, Any]:
        """(B, 3, H, W) mask logits at image size and (B, 3) predicted IoUs, as tensors."""

    def reset(self) -> None: ...


class Sam1PromptPredictor:
    """Wraps ``segment_anything.SamPredictor``."""

    def __init__(self, predictor: Any) -> None:
        self.predictor = predictor
        self.mask_threshold = predictor.model.mask_threshold

    @classmethod
    def from_model(cls, sam: Any) -> Sam1PromptPredictor:
        from segment_anything import SamPredictor

        return cls(SamPredictor(sam))

    @property
    def device(self) -> Any:
        return self.predictor.device

    def set_image(self, image: np.ndarray) -> None:
        self.predictor.set_image(image)
        self._size = image.shape[:2]

    def predict(self, points: np.ndarray) -> tuple[Any, Any]:
        import torch

        transformed = self.predictor.transform.apply_coords(points, self._size)
        in_points = torch.as_tensor(transformed, device=self.device)
        in_labels = torch.ones(in_points.shape[0], dtype=torch.int, device=in_points.device)
        masks, iou_preds, _ = self.predictor.predict_torch(
            in_points[:, None, :], in_labels[:, None], multimask_output=True, return_logits=True
        )
        return masks, iou_preds

    def reset(self) -> None:
        self.predictor.reset_image()


class Sam2PromptPredictor:
    """Wraps ``sam2.sam2_image_predictor.SAM2ImagePredictor``.

    SAM 2's hole and speck cleanup is never run: without its CUDA extension it is skipped anyway,
    and with it it was slower and found fewer of the reference's objects (docs/benchmark.md).
    """

    mask_threshold = 0.0  # SAM2AutomaticMaskGenerator's default

    def __init__(self, predictor: Any) -> None:
        self.predictor = predictor

    @classmethod
    def from_model(cls, model: Any) -> Sam2PromptPredictor:
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        return cls(SAM2ImagePredictor(model, max_hole_area=0.0, max_sprinkle_area=0.0))

    @property
    def device(self) -> Any:
        return self.predictor.device

    def set_image(self, image: np.ndarray) -> None:
        self.predictor.set_image(image)
        self._size = image.shape[:2]

    def predict(self, points: np.ndarray) -> tuple[Any, Any]:
        import torch

        points_t = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        in_points = self.predictor._transforms.transform_coords(
            points_t, normalize=True, orig_hw=self._size
        )
        in_labels = torch.ones(in_points.shape[0], dtype=torch.int, device=in_points.device)
        masks, iou_preds, _ = self.predictor._predict(
            in_points[:, None, :], in_labels[:, None], multimask_output=True, return_logits=True
        )
        return masks, iou_preds

    def reset(self) -> None:
        self.predictor.reset_predictor()
