"""Drop mask proposals that lie mostly on the background."""

from __future__ import annotations

import numpy as np

from ..structures.masks import InstanceMasks


class ForegroundFilter:
    """Keep a mask if more than ``min_fraction`` of its pixels are foreground (reference: 0.3)."""

    def __init__(self, min_fraction: float = 0.3) -> None:
        self.min_fraction = min_fraction

    def fractions(self, masks: InstanceMasks, foreground: np.ndarray) -> np.ndarray:
        """Foreground fraction of every mask (0 for empty masks)."""
        if len(masks) == 0:
            return np.zeros(0)
        inside = (
            (masks.data & foreground[None])
            .reshape(len(masks), masks.height * masks.width)
            .sum(axis=1)
        )
        return inside / np.maximum(masks.areas, 1)

    def __call__(self, masks: InstanceMasks, foreground: np.ndarray) -> InstanceMasks:
        keep = (masks.areas > 0) & (self.fractions(masks, foreground) > self.min_fraction)
        return masks.select(keep)
