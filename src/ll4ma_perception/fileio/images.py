"""Image files: RGB, greyscale, depth (16-bit PNG in millimetres or .npy in metres), labels."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MM_PER_M = 1000.0


def _read(path: str | Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"could not read image {path}")
    return image


def load_rgb(path: str | Path) -> np.ndarray:
    """HxWx3 uint8 in RGB order (greyscale is replicated, alpha dropped)."""
    image = _read(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path: str | Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def load_gray(path: str | Path) -> np.ndarray:
    """HxW uint8 (e.g. an IR image)."""
    return _read(path, cv2.IMREAD_GRAYSCALE)


def save_gray(path: str | Path, image: np.ndarray) -> None:
    cv2.imwrite(str(path), image)


def load_depth(path: str | Path) -> np.ndarray:
    """Depth in metres (float32, 0 = invalid) from a 16-bit PNG in mm or a float .npy in metres."""
    path = Path(path)
    if path.suffix == ".npy":
        depth = np.load(path)
        if np.issubdtype(depth.dtype, np.integer):
            return depth.astype(np.float32) / MM_PER_M
        return np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    depth = _read(path, cv2.IMREAD_UNCHANGED)
    if depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError(f"{path}: expected a single-channel 16-bit depth PNG in millimetres")
    return depth.astype(np.float32) / MM_PER_M


def save_depth(path: str | Path, depth_m: np.ndarray) -> None:
    """16-bit PNG in millimetres (rounded, clipped to 0..65535)."""
    depth_mm = np.nan_to_num(np.asarray(depth_m) * MM_PER_M, nan=0, posinf=0, neginf=0)
    cv2.imwrite(str(path), np.clip(np.round(depth_mm), 0, 65535).astype(np.uint16))


def save_labels(path: str | Path, labels: np.ndarray) -> None:
    """16-bit PNG label image (0 background, 1..N objects)."""
    cv2.imwrite(str(path), labels.astype(np.uint16))


def load_labels(path: str | Path) -> np.ndarray:
    return _read(path, cv2.IMREAD_UNCHANGED)
