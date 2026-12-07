"""Stereo depth with Fast-FoundationStereo (ll4ma-lab fork)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config.schema import StereoConfig
from ..structures.frames import StereoFrame
from .base import DepthEstimator
from .disparity import DisparityConverter

logger = logging.getLogger(__name__)


def to_three_channels(image: np.ndarray) -> np.ndarray:
    """FFS takes 3-channel images; greyscale (e.g. IR) is replicated."""
    if image.ndim == 2:
        return np.repeat(image[:, :, None], 3, axis=2)
    return image[:, :, :3]


class FoundationStereoEstimator(DepthEstimator):
    """Runs a loaded FFS model on a rectified pair and converts disparity to depth.

    Images are fed as float 0-255 (the model normalizes internally), padded to a multiple of
    32 and run under fp16 autocast, as in the upstream demo.
    """

    def __init__(
        self,
        model: Any,
        device: str = "cuda",
        valid_iters: int = 8,
        hierarchical: bool = False,
        scale: float = 1.0,
        converter: DisparityConverter | None = None,
        use_amp: bool = True,
    ) -> None:
        if not 0 < scale <= 1:
            raise ValueError(f"scale must be in (0, 1], got {scale}")
        self.model = model
        self.device = device
        self.valid_iters = valid_iters
        self.hierarchical = hierarchical
        self.scale = scale
        self.converter = converter or DisparityConverter()
        self.use_amp = use_amp and str(device).startswith("cuda")

    @classmethod
    def from_config(
        cls, cfg: StereoConfig, weights: Path, device: str
    ) -> FoundationStereoEstimator:
        import torch
        from fast_foundation_stereo import load_model

        if not cfg.use_torch_compile:
            torch._dynamo.config.disable = True  # process-wide; FFS decorates with torch.compile
        model = load_model(weights)
        model.args.valid_iters = cfg.valid_iters
        model.args.max_disp = cfg.max_disp
        model = model.to(device).eval()
        converter = DisparityConverter(cfg.remove_invisible)
        return cls(model, device, cfg.valid_iters, cfg.hierarchical, cfg.scale, converter)

    def to_tensor(self, image: np.ndarray):
        import torch

        array = to_three_channels(image).astype(np.float32)
        return torch.from_numpy(array).permute(2, 0, 1)[None].to(self.device)

    def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Disparity in pixels (HxW float32) of a rectified pair at its given resolution."""
        import torch
        from fast_foundation_stereo.core.utils.utils import InputPadder

        left_t, right_t = self.to_tensor(left), self.to_tensor(right)
        padder = InputPadder(left_t.shape, divis_by=32, force_square=False)
        left_t, right_t = padder.pad(left_t, right_t)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.float16):
            if self.hierarchical:
                disp = self.model.run_hierachical(
                    left_t, right_t, iters=self.valid_iters, test_mode=True, small_ratio=0.5
                )
            else:
                disp = self.model.forward(
                    left_t,
                    right_t,
                    iters=self.valid_iters,
                    test_mode=True,
                    optimize_build_volume="pytorch1",
                )
        disp = padder.unpad(disp.float())
        return disp[0, 0].cpu().numpy().clip(0, None)

    def estimate(self, frame: StereoFrame) -> np.ndarray:
        left, right = frame.left, frame.right
        height, width = left.shape[:2]
        if self.scale != 1.0:
            size = (round(width * self.scale), round(height * self.scale))
            left, right = cv2.resize(left, size), cv2.resize(right, size)
        disparity = self.disparity(left, right)
        fx = frame.calibration.intrinsics.fx * disparity.shape[1] / width
        depth = self.converter(disparity, fx, frame.calibration.baseline)
        if depth.shape != (height, width):
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        return depth
