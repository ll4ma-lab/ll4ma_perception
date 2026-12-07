"""Pinhole projection and back-projection (camera frame: x right, y down, z forward)."""

from __future__ import annotations

import numpy as np

from ..structures.camera import CameraIntrinsics


def backproject_pixels(
    u: np.ndarray, v: np.ndarray, z: np.ndarray, intrinsics: CameraIntrinsics
) -> np.ndarray:
    """3D points (N, 3) of pixels ``(u, v)`` at depths ``z`` (metres)."""
    z = np.asarray(z, dtype=np.float32)
    x = (np.asarray(u, dtype=np.float32) - intrinsics.cx) / intrinsics.fx * z
    y = (np.asarray(v, dtype=np.float32) - intrinsics.cy) / intrinsics.fy * z
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def depth_to_xyz_map(depth: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Organized point cloud (H, W, 3); pixels with depth <= 0 are all zeros."""
    v, u = np.indices(depth.shape, dtype=np.float32)
    xyz = backproject_pixels(u, v, depth, intrinsics)
    xyz[depth <= 0] = 0
    return xyz


def project_points(
    points: np.ndarray, intrinsics: CameraIntrinsics
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-pixel image coordinates ``(u, v)`` of points (N, 3) with z > 0."""
    points = np.asarray(points, dtype=np.float64)
    z = points[:, 2]
    u = intrinsics.fx * points[:, 0] / z + intrinsics.cx
    v = intrinsics.fy * points[:, 1] / z + intrinsics.cy
    return u, v
