"""Configuration dataclasses.

Defaults reproduce the quber_plus_sam reference pipeline, except ``sam.points_per_side``: 16
instead of the reference's 32, which halves the time per frame (see docs/benchmark.md).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass(frozen=True)
class SamConfig:
    """Mask proposals from SAM's automatic mask generator."""

    backend: str = "sam1"  # "sam1" (segment_anything ViT-H, reference) or "sam2"
    sam1_model_type: str = "vit_h"
    sam1_weights: str = "sam_vit_h"
    sam2_weights: str = "sam2.1_hiera_large"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    # The reference passes BGR to SAM (inherited quirk); "rgb" is what SAM was trained on.
    color_order: str = "bgr"
    # 16x16 prompt points: ~1.0 s per frame instead of ~2.1 s. 32 reproduces the reference (finds
    # a few more objects); see docs/benchmark.md.
    points_per_side: int = 16
    pred_iou_thresh: float = 0.88
    stability_score_thresh: float = 0.95
    box_nms_thresh: float = 0.7
    min_mask_region_area: int = 300

    def __post_init__(self) -> None:
        if self.backend not in ("sam1", "sam2"):
            raise ValueError(f"sam.backend must be 'sam1' or 'sam2', got {self.backend!r}")
        if self.color_order not in ("bgr", "rgb"):
            raise ValueError(f"sam.color_order must be 'bgr' or 'rgb', got {self.color_order!r}")


@dataclass(frozen=True)
class SegmentationConfig:
    """LMFFNet foreground filter, QuBER refinement and the SAM/QuBER combination."""

    working_width: int = 640
    working_height: int = 480
    depth_min_mm: float = 250.0
    depth_max_mm: float = 1500.0
    foreground_overlap: float = 0.3  # keep a SAM mask if > this fraction is foreground
    combine_overlap: float = 0.5  # attach a SAM mask to a QuBER object above this overlap
    table_overlap: float = 0.5  # with a table mask, keep objects at least this much on it
    quber_weights: str = "quber"
    lmffnet_weights: str = "lmffnet"
    quber_config: str | None = None  # None: the config shipped with the quber package


@dataclass(frozen=True)
class StereoConfig:
    """Fast-FoundationStereo depth estimation and registration into the colour camera."""

    weights: str = "ffs_23-36-37"
    valid_iters: int = 8
    max_disp: int = 192
    hierarchical: bool = False
    use_torch_compile: bool = True
    scale: float = 1.0  # resize the stereo pair before inference (<1 is faster)
    remove_invisible: bool = True  # drop left pixels not visible in the right image
    registration_hole_fill_px: int = 1  # close gaps left by forward-warping depth


@dataclass(frozen=True)
class PointCloudConfig:
    """Back-projection of masks into a segmented point cloud."""

    min_depth: float = 0.1
    max_depth: float = 3.0
    mask_erosion_px: int = 2  # shrink masks before back-projection to drop edge "flying pixels"
    include_background: bool = False
    depth_outlier_mad: float | None = None  # drop object points beyond k * MAD of the median z


@dataclass(frozen=True)
class PipelineConfig:
    device: str = "cuda"
    seed: int | None = 0
    sam: SamConfig = field(default_factory=SamConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    stereo: StereoConfig = field(default_factory=StereoConfig)
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        return _from_dict(cls, data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    def replace(self, **changes: Any) -> PipelineConfig:
        return dataclasses.replace(self, **changes)


def _from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Build a (nested) dataclass from a dict, rejecting unknown keys so typos fail loudly."""
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        default = fields[name].default_factory  # type: ignore[misc]
        if isinstance(default, type) and dataclasses.is_dataclass(default):
            value = _from_dict(default, value or {})
        kwargs[name] = value
    return cls(**kwargs)
