"""Interface of a stereo depth estimator."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..structures.frames import StereoFrame


class DepthEstimator(ABC):
    @abstractmethod
    def estimate(self, frame: StereoFrame) -> np.ndarray:
        """Depth (HxW float32 metres, 0 = invalid) in the left camera, at the left image's size."""
