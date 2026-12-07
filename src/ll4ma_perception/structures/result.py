"""What the pipeline returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .camera import CameraIntrinsics
from .masks import InstanceMasks
from .pointcloud import SegmentedPointCloud


@dataclass
class PerceptionResult:
    """Masks, depth and segmented point cloud, all in the colour camera's frame and resolution.

    ``debug`` holds intermediate outputs (SAM masks, QuBER masks, foreground, ...) for inspection.
    """

    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics
    masks: InstanceMasks
    pointcloud: SegmentedPointCloud
    debug: dict[str, Any] = field(default_factory=dict)

    @property
    def num_objects(self) -> int:
        return len(self.masks)

    @property
    def label_image(self) -> np.ndarray:
        """uint16 image: 0 background, ``i`` for object ``i`` (matches ``pointcloud.labels``)."""
        return self.masks.to_label_image()
