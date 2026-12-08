"""RGB-D foreground segmentation with QuBER's LMFFNet (objects vs. table/background)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..torch_utils import scalar, to_device
from .base import ForegroundSegmenter

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
FOREGROUND_CLASS = 2  # LMFFNet classes: 0 background, 1 table, 2 objects


def build_lmffnet_input(rgb: np.ndarray, depth_u8: np.ndarray) -> np.ndarray:
    """The (1, 6, H, W) float32 network input.

    LMFFNet was trained on OpenCV BGR images standardized with the ImageNet statistics applied
    by channel index, followed by depth/255 -- reproduced exactly here.
    """
    bgr = rgb[:, :, ::-1].astype(np.float64)
    color = ((bgr / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    depth = depth_u8.astype(np.float32) / 255.0
    stacked = np.concatenate([color, depth], axis=2)  # H, W, 6
    return np.ascontiguousarray(stacked.transpose(2, 0, 1)[None])


def lmffnet_input_tensor(rgb: np.ndarray, depth_u8: np.ndarray, device: str) -> Any:
    """:func:`build_lmffnet_input`, computed with torch on ``device``: the same values."""
    import torch

    f64, f32 = torch.float64, torch.float32
    bgr = to_device(rgb, device).flip(-1).to(f64)
    mean = torch.tensor(IMAGENET_MEAN, dtype=f64, device=device)
    std = torch.tensor(IMAGENET_STD, dtype=f64, device=device)
    color = ((bgr / scalar(255.0, f64, device) - mean) / std).to(f32)
    depth = to_device(depth_u8, device).to(f32) / scalar(255.0, f32, device)
    return torch.cat([color, depth], 2).permute(2, 0, 1)[None].contiguous()


class LmffnetForeground(ForegroundSegmenter):
    """Wraps an LMFFNet module (or any callable mapping a (1,6,H,W) tensor to class logits)."""

    def __init__(self, network: Callable, device: str = "cpu") -> None:
        self.network = network
        self.device = device

    @classmethod
    def from_weights(cls, weights: Path, device: str) -> LmffnetForeground:
        import torch
        from quber.lmffnet import LMFFNet

        network = LMFFNet()
        checkpoint = torch.load(str(weights), map_location="cpu", weights_only=True)
        network.load_state_dict(checkpoint["model"])
        return cls(network.to(device).eval(), device)

    def segment(self, rgb: np.ndarray, depth_u8: np.ndarray) -> np.ndarray:
        import torch

        x = lmffnet_input_tensor(rgb, depth_u8, self.device)
        with torch.no_grad():
            logits = self.network(x)
        return (logits[0].argmax(dim=0) == FOREGROUND_CLASS).cpu().numpy()
