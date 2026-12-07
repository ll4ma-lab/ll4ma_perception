"""Turn masks + registered depth into a labelled point cloud."""

from __future__ import annotations

import cv2
import numpy as np

from ..config.schema import PointCloudConfig
from ..structures.camera import CameraIntrinsics
from ..structures.masks import InstanceMasks
from ..structures.pointcloud import SegmentedPointCloud
from .projection import backproject_pixels


class PointCloudBuilder:
    """Back-projects masked pixels; label ``i + 1`` for mask ``i``, 0 for background.

    Masks are eroded by ``mask_erosion_px`` first, because depth at object edges mixes
    foreground and background ("flying pixels"). Points outside ``[min_depth, max_depth]``
    are dropped. ``depth_outlier_mad`` optionally drops object points whose depth is more than
    ``k`` median absolute deviations from the object's median depth.
    """

    def __init__(
        self,
        min_depth: float = 0.1,
        max_depth: float = 3.0,
        mask_erosion_px: int = 2,
        include_background: bool = False,
        depth_outlier_mad: float | None = None,
    ) -> None:
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.mask_erosion_px = mask_erosion_px
        self.include_background = include_background
        self.depth_outlier_mad = depth_outlier_mad

    @classmethod
    def from_config(cls, cfg: PointCloudConfig) -> PointCloudBuilder:
        return cls(
            cfg.min_depth,
            cfg.max_depth,
            cfg.mask_erosion_px,
            cfg.include_background,
            cfg.depth_outlier_mad,
        )

    def erode(self, mask: np.ndarray) -> np.ndarray:
        if self.mask_erosion_px <= 0:
            return mask
        size = 2 * self.mask_erosion_px + 1
        kernel = np.ones((size, size), np.uint8)
        return cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT) > 0

    def label_image(self, masks: InstanceMasks) -> np.ndarray:
        """int32 labels of the eroded masks (later masks win where they overlap)."""
        labels = np.zeros((masks.height, masks.width), dtype=np.int32)
        for i, mask in enumerate(masks):
            labels[self.erode(mask)] = i + 1
        return labels

    def valid_depth(self, depth: np.ndarray) -> np.ndarray:
        return np.isfinite(depth) & (depth >= self.min_depth) & (depth <= self.max_depth)

    def build(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: CameraIntrinsics,
        masks: InstanceMasks,
    ) -> SegmentedPointCloud:
        labels = self.label_image(masks)
        select = self.valid_depth(depth)
        if not self.include_background:
            select &= labels > 0
        v, u = np.nonzero(select)
        points = backproject_pixels(u, v, depth[v, u], intrinsics)
        cloud = SegmentedPointCloud(points, rgb[v, u], labels[v, u], np.stack([u, v], axis=1))
        if self.depth_outlier_mad is not None:
            cloud = self.remove_depth_outliers(cloud, self.depth_outlier_mad)
        return cloud

    @staticmethod
    def remove_depth_outliers(cloud: SegmentedPointCloud, k: float) -> SegmentedPointCloud:
        """Per object, keep points with ``|z - median| <= k * MAD`` (MAD floored at 1 mm)."""
        keep = np.ones(len(cloud), dtype=bool)
        for label in cloud.object_ids:
            idx = np.flatnonzero(cloud.labels == label)
            z = cloud.points[idx, 2]
            median = np.median(z)
            mad = max(float(np.median(np.abs(z - median))), 1e-3)
            keep[idx] = np.abs(z - median) <= k * mad
        return cloud.subset(keep)
