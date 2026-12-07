"""Reproject a depth image into another camera (e.g. RealSense IR1 -> colour camera)."""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry.projection import backproject_pixels, project_points
from ..structures.camera import CameraIntrinsics, RigidTransform


class DepthRegistrar:
    """Forward-warps depth with a z-buffer (the nearest surface wins at each target pixel).

    Forward warping leaves small gaps where the target samples more densely than the source;
    zero pixels with a valid neighbour within ``hole_fill_px`` take the nearest (smallest)
    neighbouring depth.
    """

    def __init__(self, hole_fill_px: int = 1) -> None:
        self.hole_fill_px = hole_fill_px

    def __call__(
        self,
        depth: np.ndarray,
        source: CameraIntrinsics,
        target: CameraIntrinsics,
        target_from_source: RigidTransform,
    ) -> np.ndarray:
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
        points = target_from_source.apply(backproject_pixels(u, v, depth[v, u], source))
        points = points[points[:, 2] > 0]
        u_t, v_t = project_points(points, target)
        u_t, v_t = np.round(u_t).astype(np.int64), np.round(v_t).astype(np.int64)
        inside = (u_t >= 0) & (u_t < target.width) & (v_t >= 0) & (v_t < target.height)
        registered = np.full((target.height, target.width), np.inf, dtype=np.float32)
        np.minimum.at(registered, (v_t[inside], u_t[inside]), points[inside, 2])
        registered[np.isinf(registered)] = 0
        return self.fill_holes(registered)

    def fill_holes(self, depth: np.ndarray) -> np.ndarray:
        if self.hole_fill_px <= 0:
            return depth
        size = 2 * self.hole_fill_px + 1
        with_inf = np.where(depth > 0, depth, np.inf).astype(np.float32)
        nearest = cv2.erode(
            with_inf,
            np.ones((size, size), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=np.inf,
        )
        filled = np.where((depth == 0) & np.isfinite(nearest), nearest, depth)
        return filled.astype(np.float32)
