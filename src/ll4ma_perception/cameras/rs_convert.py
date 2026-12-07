"""Conversions from pyrealsense2 calibration objects (separate, so they test without a camera)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..structures.camera import CameraIntrinsics, RigidTransform


def intrinsics_from_rs(intr: Any) -> CameraIntrinsics:
    """From ``rs.intrinsics`` (distortion is ignored: D4xx IR streams are rectified)."""
    return CameraIntrinsics(intr.fx, intr.fy, intr.ppx, intr.ppy, intr.width, intr.height)


def transform_from_rs(extr: Any) -> RigidTransform:
    """From ``rs.extrinsics`` (``a.get_extrinsics_to(b)`` maps points in a to b: ``b_from_a``).

    librealsense stores the rotation column-major.
    """
    rotation = np.asarray(extr.rotation, dtype=np.float64).reshape(3, 3).T
    return RigidTransform(rotation, np.asarray(extr.translation, dtype=np.float64))


def baseline_from_rs(left_to_right: Any) -> float:
    """Stereo baseline in metres from the IR1 -> IR2 extrinsics."""
    return float(abs(left_to_right.translation[0]))
