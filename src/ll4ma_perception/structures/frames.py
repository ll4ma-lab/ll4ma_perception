"""Input frames: an RGB-D frame, or a rectified stereo pair (optionally with a colour camera)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import CameraIntrinsics, RigidTransform


def _check_rgb(image: np.ndarray, name: str) -> None:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"{name} must be an HxWx3 uint8 RGB image, got {image.shape} {image.dtype}"
        )


def _check_size(shape: tuple[int, ...], intrinsics: CameraIntrinsics, name: str) -> None:
    if (shape[1], shape[0]) != intrinsics.size:
        raise ValueError(
            f"{name} is {shape[1]}x{shape[0]} but its intrinsics are for {intrinsics.size}"
        )


@dataclass
class RGBDFrame:
    """A colour image with depth registered to it.

    ``rgb`` is HxWx3 uint8 in RGB order; ``depth`` is HxW float32 in metres, 0 where invalid.
    """

    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics

    def __post_init__(self) -> None:
        _check_rgb(self.rgb, "rgb")
        self.depth = np.asarray(self.depth, dtype=np.float32)
        if self.depth.shape != self.rgb.shape[:2]:
            raise ValueError(f"depth {self.depth.shape} must match rgb {self.rgb.shape[:2]}")
        _check_size(self.rgb.shape, self.intrinsics, "rgb")

    @property
    def height(self) -> int:
        return self.rgb.shape[0]

    @property
    def width(self) -> int:
        return self.rgb.shape[1]


@dataclass(frozen=True)
class StereoCalibration:
    """Calibration of a rectified stereo pair: shared intrinsics and the baseline in metres."""

    intrinsics: CameraIntrinsics
    baseline: float

    def __post_init__(self) -> None:
        if self.baseline <= 0:
            raise ValueError(f"baseline must be positive (metres), got {self.baseline}")


@dataclass
class StereoFrame:
    """A rectified stereo pair, optionally with a separate colour camera.

    ``left``/``right`` are HxW (e.g. IR) or HxWx3 uint8 images. When ``color`` is given, the depth
    estimated in the left camera is reprojected into the colour camera using ``color_from_left``
    and segmentation runs on ``color``; otherwise the left image is used as the colour image.
    """

    left: np.ndarray
    right: np.ndarray
    calibration: StereoCalibration
    color: np.ndarray | None = None
    color_intrinsics: CameraIntrinsics | None = None
    color_from_left: RigidTransform | None = None

    def __post_init__(self) -> None:
        if self.left.shape != self.right.shape:
            raise ValueError(f"left {self.left.shape} and right {self.right.shape} differ")
        if self.left.dtype != np.uint8 or self.left.ndim not in (2, 3):
            raise ValueError("stereo images must be HxW or HxWx3 uint8")
        _check_size(self.left.shape, self.calibration.intrinsics, "left")
        color_parts = (self.color, self.color_intrinsics, self.color_from_left)
        if any(p is not None for p in color_parts) and not all(p is not None for p in color_parts):
            raise ValueError("color, color_intrinsics and color_from_left must be given together")
        if self.color is not None:
            _check_rgb(self.color, "color")
            _check_size(self.color.shape, self.color_intrinsics, "color")

    @property
    def has_color_camera(self) -> bool:
        return self.color is not None

    def left_as_rgb(self) -> np.ndarray:
        """The left image as HxWx3 (greyscale replicated to three channels)."""
        if self.left.ndim == 2:
            return np.repeat(self.left[:, :, None], 3, axis=2)
        return self.left
