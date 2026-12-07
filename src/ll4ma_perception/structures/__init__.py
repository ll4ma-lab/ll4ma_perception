"""Plain data containers shared by every stage (numpy only, no torch)."""

from .camera import CameraIntrinsics, RigidTransform
from .frames import RGBDFrame, StereoCalibration, StereoFrame
from .masks import InstanceMasks
from .pointcloud import SegmentedPointCloud
from .result import PerceptionResult

__all__ = [
    "CameraIntrinsics",
    "InstanceMasks",
    "PerceptionResult",
    "RGBDFrame",
    "RigidTransform",
    "SegmentedPointCloud",
    "StereoCalibration",
    "StereoFrame",
]
