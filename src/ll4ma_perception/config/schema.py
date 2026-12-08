"""Configuration dataclasses.

Defaults follow the quber_plus_sam reference pipeline, with speed settings on top. ``sam.backend``
picks the mask proposer: SAM ViT-H (the default), SAM 2.1 or FastSAM. Speed settings:
``sam.points_per_side`` 16 instead of 32 (finds a few fewer objects), and fp16, ``torch.compile``,
our GPU mask generator, TF32 and running SAM while depth is estimated (same objects). See
docs/benchmark.md and docs/speedups.md.
``sam.precision: fp32``, ``sam.compile: false``, ``sam.mask_generator: sam``, ``allow_tf32: false``
and ``sam.points_per_side: 32`` give the reference exactly.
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

    # "sam1": segment_anything ViT-H, closest to the reference. "sam2": SAM 2.1, about twice as
    # fast but finds fewer of the reference's objects. "fastsam": FastSAM (a YOLOv8 segmentation
    # network trained on SAM's data, via ultralytics; the ``fastsam`` extra). See docs/benchmark.md.
    backend: str = "sam1"
    sam1_model_type: str = "vit_h"
    sam1_weights: str = "sam_vit_h"
    sam2_weights: str = "sam2.1_hiera_base_plus"
    sam2_config: str | None = None  # None: derived from sam2_weights (see sam2_config_path)
    # FastSAM settings (backend "fastsam" only). The SAM 1/2 settings below do not apply to it,
    # except ``precision``; it always gets the BGR image ultralytics expects.
    # FastSAM-x at 640 (the working width, so no upscaling): same objects and frame time as
    # FastSAM's usual 1024 on the sample frame. FastSAM-s split more objects (docs/benchmark.md).
    fastsam_weights: str = "fastsam_x"  # "fastsam_x" or "fastsam_s"
    fastsam_imgsz: int = 640  # the network's input size (longest side)
    fastsam_conf: float = 0.4  # confidence threshold for a mask
    fastsam_iou: float = 0.9  # NMS IoU threshold between masks
    # The reference passes BGR to SAM (inherited quirk); "rgb" is what SAM was trained on.
    color_order: str = "bgr"
    # 16x16 prompt points: about half the time of the reference's 32 (finds a few fewer
    # objects); see docs/benchmark.md.
    points_per_side: int = 16
    pred_iou_thresh: float = 0.88
    stability_score_thresh: float = 0.95
    box_nms_thresh: float = 0.7
    min_mask_region_area: int = 300
    # Speed settings (docs/speedups.md); none changes which objects are found.
    precision: str = "fp16"  # SAM's image encoder and prompt decoder: "fp16" or "fp32"
    compile: bool = True  # torch.compile the prompt decoder (and SAM 1's image encoder)
    mask_generator: str = "gpu"  # "gpu": ours, same output, masks stay on the GPU; "sam": SAM's

    def __post_init__(self) -> None:
        _check_choice("sam.backend", self.backend, ("sam1", "sam2", "fastsam"))
        _check_choice("sam.color_order", self.color_order, ("bgr", "rgb"))
        _check_choice("sam.precision", self.precision, ("fp16", "fp32"))
        _check_choice("sam.mask_generator", self.mask_generator, ("gpu", "sam"))

    @property
    def sam2_config_path(self) -> str:
        """``sam2_config``, or the SAM 2.1 model config matching ``sam2_weights``."""
        if self.sam2_config is not None:
            return self.sam2_config
        size = self.sam2_weights.removeprefix("sam2.1_hiera_")
        if size not in SAM2_CONFIG_SUFFIX:
            raise ValueError(
                f"cannot derive sam.sam2_config from sam.sam2_weights={self.sam2_weights!r}; "
                "set sam.sam2_config"
            )
        return f"configs/sam2.1/sam2.1_hiera_{SAM2_CONFIG_SUFFIX[size]}.yaml"


SAM2_CONFIG_SUFFIX = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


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
    allow_tf32: bool = True  # TF32 matrix maths on Ampere+ GPUs: faster, same objects
    # On CUDA, compute SAM's proposals in a second thread and CUDA stream while the depth branch
    # (stereo depth, preprocessing, LMFFNet) runs: same masks, 20-40 ms less per frame.
    overlap_depth: bool = True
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
