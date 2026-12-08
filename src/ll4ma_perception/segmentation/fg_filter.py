"""Drop mask proposals that lie mostly on the background."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..structures.masks import InstanceMasks
from ..torch_utils import to_device


class ForegroundFilter:
    """Keep a mask if more than ``min_fraction`` of its pixels are foreground (reference: 0.3).

    The pixel counts run with torch on ``device``.
    """

    def __init__(self, min_fraction: float = 0.3, device: str = "cpu") -> None:
        self.min_fraction = min_fraction
        self.device = device

    def fractions(self, masks: InstanceMasks, foreground: np.ndarray) -> np.ndarray:
        """Foreground fraction of every mask (0 for empty masks)."""
        if len(masks) == 0:
            return np.zeros(0)
        return self._fractions(*self._counts(masks, foreground)).cpu().numpy()

    def __call__(self, masks: InstanceMasks, foreground: np.ndarray) -> InstanceMasks:
        if len(masks) == 0:
            return masks
        inside, areas = self._counts(masks, foreground)
        keep = (areas > 0) & (self._fractions(inside, areas) > self.min_fraction)
        return masks.select(keep.cpu().numpy())

    def _counts(self, masks: InstanceMasks, foreground: np.ndarray) -> tuple[Any, Any]:
        """Foreground pixels and all pixels of each mask, as int64 tensors."""
        data = to_device(masks.data, self.device).flatten(1)
        fg = to_device(np.asarray(foreground, dtype=bool), self.device).flatten()
        return (data & fg).sum(1), data.sum(1)

    @staticmethod
    def _fractions(inside: Any, areas: Any) -> Any:
        return inside.double() / areas.clamp(min=1).double()  # float64, as numpy's int / int
