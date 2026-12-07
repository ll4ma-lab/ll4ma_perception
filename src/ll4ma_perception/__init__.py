"""ll4ma_perception: images in, segmented point cloud out.

Heavy dependencies (torch, detectron2, SAM, FFS) are imported only when models are built.
"""

from .config import PipelineConfig
from .pipeline import PerceptionPipeline
from .structures import (
    CameraIntrinsics,
    InstanceMasks,
    PerceptionResult,
    RGBDFrame,
    RigidTransform,
    SegmentedPointCloud,
    StereoCalibration,
    StereoFrame,
)

__version__ = "0.1.0"

__all__ = [
    "CameraIntrinsics",
    "InstanceMasks",
    "PerceptionPipeline",
    "PerceptionResult",
    "PipelineConfig",
    "RGBDFrame",
    "RigidTransform",
    "SegmentedPointCloud",
    "StereoCalibration",
    "StereoFrame",
]
