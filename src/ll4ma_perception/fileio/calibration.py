"""Intrinsics, transforms and stereo calibration as plain dicts / YAML / FFS ``K.txt``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..structures.camera import CameraIntrinsics, RigidTransform
from ..structures.frames import StereoCalibration


def intrinsics_to_dict(intrinsics: CameraIntrinsics) -> dict[str, Any]:
    return {
        "fx": intrinsics.fx,
        "fy": intrinsics.fy,
        "cx": intrinsics.cx,
        "cy": intrinsics.cy,
        "width": intrinsics.width,
        "height": intrinsics.height,
    }


def intrinsics_from_dict(data: dict[str, Any]) -> CameraIntrinsics:
    """Accepts ``fx/fy/cx/cy/width/height`` or ``K`` (3x3) with ``width/height``."""
    if "K" in data:
        return CameraIntrinsics.from_matrix(
            np.array(data["K"]), int(data["width"]), int(data["height"])
        )
    return CameraIntrinsics(
        float(data["fx"]),
        float(data["fy"]),
        float(data["cx"]),
        float(data["cy"]),
        int(data["width"]),
        int(data["height"]),
    )


def transform_to_dict(transform: RigidTransform) -> dict[str, Any]:
    return {"rotation": transform.rotation.tolist(), "translation": transform.translation.tolist()}


def transform_from_dict(data: dict[str, Any]) -> RigidTransform:
    return RigidTransform(np.array(data["rotation"]), np.array(data["translation"]))


def stereo_to_dict(calibration: StereoCalibration) -> dict[str, Any]:
    return {
        "intrinsics": intrinsics_to_dict(calibration.intrinsics),
        "baseline": calibration.baseline,
    }


def stereo_from_dict(data: dict[str, Any]) -> StereoCalibration:
    return StereoCalibration(intrinsics_from_dict(data["intrinsics"]), float(data["baseline"]))


def load_intrinsics(path: str | Path) -> CameraIntrinsics:
    """Intrinsics from a YAML/JSON file (see :func:`intrinsics_from_dict`)."""
    with open(path) as f:
        return intrinsics_from_dict(yaml.safe_load(f))


def save_intrinsics(path: str | Path, intrinsics: CameraIntrinsics) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(intrinsics_to_dict(intrinsics), f, sort_keys=False)


def load_ffs_k_txt(path: str | Path, width: int, height: int) -> StereoCalibration:
    """Fast-FoundationStereo's ``K.txt``: line 1 the flattened 3x3 K, line 2 the baseline (m)."""
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    K = np.array([float(x) for x in lines[0]]).reshape(3, 3)
    return StereoCalibration(CameraIntrinsics.from_matrix(K, width, height), float(lines[1][0]))
