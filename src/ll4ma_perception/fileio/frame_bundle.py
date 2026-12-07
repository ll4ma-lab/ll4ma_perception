"""A captured frame on disk: colour, stereo pair, optional sensor depth, and calibration.

Layout of a bundle directory::

    calibration.yaml   colour intrinsics, stereo calibration, color_from_left
    color.png          RGB image (colour camera)
    left.png right.png rectified stereo pair (e.g. RealSense IR1/IR2)
    depth.png          optional: sensor depth registered to colour, 16-bit mm
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..structures.camera import CameraIntrinsics, RigidTransform
from ..structures.frames import RGBDFrame, StereoCalibration, StereoFrame
from . import calibration as calib
from .images import load_depth, load_gray, load_rgb, save_depth, save_gray, save_rgb


@dataclass
class FrameBundle:
    color: np.ndarray
    color_intrinsics: CameraIntrinsics
    left: np.ndarray
    right: np.ndarray
    stereo: StereoCalibration
    color_from_left: RigidTransform
    depth: np.ndarray | None = None  # sensor depth registered to colour, metres

    def to_stereo_frame(self) -> StereoFrame:
        return StereoFrame(
            self.left,
            self.right,
            self.stereo,
            self.color,
            self.color_intrinsics,
            self.color_from_left,
        )

    def to_rgbd_frame(self) -> RGBDFrame:
        """The colour image with the *sensor* depth (needs ``depth``)."""
        if self.depth is None:
            raise ValueError("this bundle has no sensor depth; use to_stereo_frame()")
        return RGBDFrame(self.color, self.depth, self.color_intrinsics)

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_rgb(directory / "color.png", self.color)
        save_gray(directory / "left.png", self.left)
        save_gray(directory / "right.png", self.right)
        if self.depth is not None:
            save_depth(directory / "depth.png", self.depth)
        data = {
            "color_intrinsics": calib.intrinsics_to_dict(self.color_intrinsics),
            "stereo": calib.stereo_to_dict(self.stereo),
            "color_from_left": calib.transform_to_dict(self.color_from_left),
        }
        with open(directory / "calibration.yaml", "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> FrameBundle:
        directory = Path(directory)
        with open(directory / "calibration.yaml") as f:
            data = yaml.safe_load(f)
        depth_path = directory / "depth.png"
        return cls(
            color=load_rgb(directory / "color.png"),
            color_intrinsics=calib.intrinsics_from_dict(data["color_intrinsics"]),
            left=load_gray(directory / "left.png"),
            right=load_gray(directory / "right.png"),
            stereo=calib.stereo_from_dict(data["stereo"]),
            color_from_left=calib.transform_from_dict(data["color_from_left"]),
            depth=load_depth(depth_path) if depth_path.exists() else None,
        )
