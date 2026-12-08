"""Depth -> 8-bit, 3-channel image, as QuBER and LMFFNet were trained on.

Equivalent to ``quber.preprocess_utils.normalize_depth`` / ``inpaint_depth`` (tested for
parity), but without modifying the input in place and taking depth in metres.
"""

from __future__ import annotations

import cv2
import numpy as np


class DepthNormalizer:
    """Clip depth to ``[min_mm, max_mm]`` and map it linearly to 0..255 (floor), 3 channels."""

    def __init__(self, min_mm: float = 250.0, max_mm: float = 1500.0) -> None:
        if not 0 <= min_mm < max_mm:
            raise ValueError(f"need 0 <= min_mm < max_mm, got {min_mm}, {max_mm}")
        self.min_mm = min_mm
        self.max_mm = max_mm

    def __call__(self, depth_m: np.ndarray) -> np.ndarray:
        # Round away float32 metre->mm error (e.g. 1.234 m -> 1233.99997 mm) so the result
        # floors exactly like the reference, which works on integer millimetres.
        depth_mm = np.round(np.asarray(depth_m, dtype=np.float64) * 1000.0, 3)
        depth_mm = np.clip(depth_mm, self.min_mm, self.max_mm)
        scaled = (depth_mm - self.min_mm) / (self.max_mm - self.min_mm) * 255
        return np.repeat(scaled.astype(np.uint8)[:, :, None], 3, axis=2)


class DepthInpainter:
    """Fill zero pixels of a normalized depth image with OpenCV's Telea inpainting.

    Zero means "at or below ``min_mm``", which includes invalid (0) depth. When the channels
    are identical, as :class:`DepthNormalizer` makes them, one channel is inpainted and copied:
    OpenCV inpaints each channel the same way, so the result is the same, in half the time.
    """

    def __init__(self, kernel_size: int = 3, dilate: bool = True) -> None:
        self.kernel_size = kernel_size
        self.dilate = dilate

    def __call__(self, depth_u8: np.ndarray) -> np.ndarray:
        mask = np.all(depth_u8 == 0, axis=2).astype(np.uint8)
        if self.dilate:
            kernel = np.ones((self.kernel_size, self.kernel_size), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        if (depth_u8 == depth_u8[:, :, :1]).all():
            first = np.ascontiguousarray(depth_u8[:, :, 0])
            inpainted = cv2.inpaint(first, mask, self.kernel_size, cv2.INPAINT_TELEA)
            inpainted = np.repeat(inpainted[:, :, None], depth_u8.shape[2], axis=2)
        else:
            inpainted = cv2.inpaint(depth_u8, mask, self.kernel_size, cv2.INPAINT_TELEA)
        return np.where(depth_u8 == 0, inpainted, depth_u8)
