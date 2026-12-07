"""Interfaces of the segmentation stages, so each can be swapped or stubbed in tests.

All images here are at the working resolution (640x480 by default). Colour images are RGB.
``depth_u8`` is the normalized, inpainted 3-channel depth from :mod:`..preprocessing`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..structures.masks import InstanceMasks


class MaskProposer(ABC):
    """Proposes object masks from a colour image (e.g. SAM in automatic mode)."""

    @abstractmethod
    def propose(self, rgb: np.ndarray) -> InstanceMasks: ...


class ForegroundSegmenter(ABC):
    """Predicts which pixels belong to objects (vs. table and background)."""

    @abstractmethod
    def segment(self, rgb: np.ndarray, depth_u8: np.ndarray) -> np.ndarray:
        """HxW bool foreground mask."""


@dataclass
class RefinementOutput:
    """Refined masks plus QuBER's boundary-error map (HxW uint8: 0 TP, 1 TN, 2 FP, 3 FN)."""

    masks: InstanceMasks
    boundary_errors: np.ndarray | None = None


class MaskRefiner(ABC):
    """Turns rough initial masks into one mask per object (e.g. QuBER)."""

    @abstractmethod
    def refine(
        self, rgb: np.ndarray, depth_u8: np.ndarray, initial: InstanceMasks
    ) -> RefinementOutput: ...
