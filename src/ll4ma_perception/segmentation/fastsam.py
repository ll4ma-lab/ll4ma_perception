"""Mask proposals from FastSAM in "everything" mode (needs the ``fastsam`` extra).

FastSAM is a YOLOv8 instance-segmentation network trained on SAM's SA-1B masks. It proposes every
object in one pass, with no prompt grid. It runs through ``ultralytics`` (AGPL-3.0).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..config.schema import SamConfig
from ..structures.masks import InstanceMasks
from .base import MaskProposer


class FastSamModel(Protocol):
    """What we use of ``ultralytics.FastSAM``: one result per image, with ``.masks``."""

    def predict(self, source: np.ndarray, **kwargs: Any) -> list[Any]: ...


def predict_kwargs(cfg: SamConfig, device: str) -> dict[str, Any]:
    """Arguments for ``FastSAM.predict``: ``cfg``'s settings, with masks at the input size."""
    return {
        "device": device,
        "imgsz": cfg.fastsam_imgsz,
        "conf": cfg.fastsam_conf,
        "iou": cfg.fastsam_iou,
        # fp16 on CUDA; None is fp32 (ultralytics' replacement for its deprecated ``half``).
        "quantize": 16 if cfg.precision == "fp16" and str(device).startswith("cuda") else None,
        "retina_masks": True,
        "verbose": False,
    }


class FastSamProposer(MaskProposer):
    """Wraps a FastSAM model; the masks come in its order (most confident first)."""

    def __init__(self, model: FastSamModel, kwargs: dict[str, Any] | None = None) -> None:
        self.model = model
        self.kwargs = dict(kwargs or {})

    @classmethod
    def from_config(cls, cfg: SamConfig, weights: Path, device: str) -> FastSamProposer:
        # Offline: no usage analytics and no package auto-installs. Set YOLO_OFFLINE=0 to undo.
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics import FastSAM

        return cls(FastSAM(str(weights)), predict_kwargs(cfg, device))

    def propose(self, rgb: np.ndarray) -> InstanceMasks:
        height, width = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])  # ultralytics reads numpy images as BGR
        masks = self.model.predict(bgr, **self.kwargs)[0].masks
        if masks is None or len(masks) == 0:
            return InstanceMasks.empty(height, width)
        data = masks_to_numpy(masks.data)
        if data.shape[1:] != (height, width):
            raise RuntimeError(f"FastSAM masks are {data.shape[1:]}, expected {(height, width)}")
        return InstanceMasks(data)


def masks_to_numpy(data: Any) -> np.ndarray:
    """``(N, H, W)`` bool numpy masks from ultralytics' mask data (a tensor or an array)."""
    if hasattr(data, "cpu"):
        return (data > 0.5).cpu().numpy()
    return np.asarray(data) > 0.5
