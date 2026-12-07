"""Disparity (pixels) -> depth (metres) for a rectified stereo pair."""

from __future__ import annotations

import numpy as np


class DisparityConverter:
    """``depth = fx * baseline / disparity``; non-positive or non-finite disparity gives 0.

    With ``remove_invisible``, left pixels whose match would fall left of the right image
    (``u - d < 0``) are also invalid, as in the Fast-FoundationStereo demo.
    """

    def __init__(self, remove_invisible: bool = True) -> None:
        self.remove_invisible = remove_invisible

    def valid_mask(self, disparity: np.ndarray) -> np.ndarray:
        valid = np.isfinite(disparity) & (disparity > 0)
        if self.remove_invisible:
            u = np.arange(disparity.shape[1], dtype=np.float32)[None, :]
            valid &= (u - disparity) >= 0
        return valid

    def __call__(self, disparity: np.ndarray, fx: float, baseline: float) -> np.ndarray:
        disparity = np.asarray(disparity, dtype=np.float32)
        valid = self.valid_mask(disparity)
        depth = np.zeros_like(disparity)
        depth[valid] = fx * baseline / disparity[valid]
        return depth
