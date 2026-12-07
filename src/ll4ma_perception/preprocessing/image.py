"""Resizing between the caller's resolution and the models' fixed working resolution."""

from __future__ import annotations

import cv2
import numpy as np

from ..structures.masks import InstanceMasks


class ImageResizer:
    """Resize to and from the working size (640x480 for QuBER/LMFFNet).

    Like the reference, images are stretched (aspect ratio is not kept), colour uses bilinear
    and depth/masks use nearest-neighbour interpolation.
    """

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def color(self, image: np.ndarray) -> np.ndarray:
        if image.shape[:2] == (self.height, self.width):
            return image
        return cv2.resize(image, self.size)

    def nearest(self, image: np.ndarray) -> np.ndarray:
        if image.shape[:2] == (self.height, self.width):
            return image
        return cv2.resize(image, self.size, interpolation=cv2.INTER_NEAREST)

    def masks_to_working(self, masks: InstanceMasks) -> InstanceMasks:
        return masks.resized(self.width, self.height)

    @staticmethod
    def masks_to(masks: InstanceMasks, width: int, height: int) -> InstanceMasks:
        return masks.resized(width, height)
