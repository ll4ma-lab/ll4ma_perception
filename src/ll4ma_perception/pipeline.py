"""Images in, segmented point cloud out."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from .config.schema import PipelineConfig
from .depth.base import DepthEstimator
from .depth.registration import DepthRegistrar
from .geometry.cloud_builder import PointCloudBuilder
from .segmentation.background import BackgroundProposer
from .segmentation.segmenter import InstanceSegmenter
from .segmentation.torch_speedups import configure_tf32
from .structures.camera import CameraIntrinsics
from .structures.frames import RGBDFrame, StereoFrame
from .structures.masks import InstanceMasks
from .structures.result import PerceptionResult
from .weights.store import WeightStore

logger = logging.getLogger(__name__)


class PerceptionPipeline:
    """SAM + QuBER instance segmentation on RGB-D, with optional Fast-FoundationStereo depth.

    >>> pipe = PerceptionPipeline.from_config()
    >>> result = pipe.segment_rgbd(rgb, depth_m, intrinsics)    # colour + registered depth
    >>> result = pipe.segment_stereo(stereo_frame)              # depth from a stereo pair
    >>> result.pointcloud.object(1).points                      # (N, 3) metres, camera frame
    """

    def __init__(
        self,
        segmenter: InstanceSegmenter,
        cloud_builder: PointCloudBuilder | None = None,
        depth_estimator: DepthEstimator | Callable[[], DepthEstimator] | None = None,
        registrar: DepthRegistrar | None = None,
        overlap_device: str | None = None,
    ) -> None:
        """``overlap_device``: a CUDA device to compute SAM's proposals on in a second thread
        and stream, overlapping the depth branch (from the second frame of each kind and size
        on); ``None`` runs every stage in turn."""
        self.segmenter = segmenter
        self.cloud_builder = cloud_builder or PointCloudBuilder()
        self._depth_estimator = depth_estimator
        self.registrar = registrar or DepthRegistrar()
        self._background = (
            BackgroundProposer(segmenter.propose, overlap_device) if overlap_device else None
        )

    @classmethod
    def from_config(
        cls, config: PipelineConfig | str | Path | None = None, store: WeightStore | None = None
    ) -> PerceptionPipeline:
        """Build with real models. The stereo model is loaded on first stereo call."""
        cfg = load_config(config)
        store = store or WeightStore()
        if cfg.seed is not None:
            seed_everything(cfg.seed)
        configure_tf32(cfg.allow_tf32)
        logger.info("Loading segmentation models on %s", cfg.device)
        segmenter = InstanceSegmenter.from_config(cfg, store)

        def load_stereo() -> DepthEstimator:
            from .depth.ffs import FoundationStereoEstimator

            logger.info("Loading Fast-FoundationStereo (%s)", cfg.stereo.weights)
            weights = store.resolve(cfg.stereo.weights)
            return FoundationStereoEstimator.from_config(cfg.stereo, weights, cfg.device)

        return cls(
            segmenter,
            PointCloudBuilder.from_config(cfg.pointcloud),
            load_stereo,
            DepthRegistrar(cfg.stereo.registration_hole_fill_px, cfg.device),
            overlap_device=cfg.device if cfg.overlap_depth and is_cuda(cfg.device) else None,
        )

    @property
    def depth_estimator(self) -> DepthEstimator:
        if self._depth_estimator is None:
            raise RuntimeError("this pipeline has no stereo depth estimator")
        if not isinstance(self._depth_estimator, DepthEstimator):
            self._depth_estimator = self._depth_estimator()  # lazy factory
        return self._depth_estimator

    # ------------------------------------------------------------------ main entry points
    def segment(
        self, frame: RGBDFrame | StereoFrame, table_mask: np.ndarray | None = None
    ) -> PerceptionResult:
        """Segment an RGB-D frame, or a stereo frame (depth estimated first)."""
        if isinstance(frame, StereoFrame):
            return self.segment_stereo(frame, table_mask)
        return self.segment_rgbd(frame.rgb, frame.depth, frame.intrinsics, table_mask)

    def segment_rgbd(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: CameraIntrinsics,
        table_mask: np.ndarray | None = None,
    ) -> PerceptionResult:
        """``rgb``: HxWx3 uint8 RGB; ``depth``: HxW metres registered to ``rgb`` (0 = invalid)."""
        frame = RGBDFrame(rgb, depth, intrinsics)
        key = ("rgbd", frame.rgb.shape)
        result = self._segment(frame, table_mask, self._start_proposals(frame.rgb, key))
        self._frame_done(key)
        return result

    def segment_stereo(
        self, frame: StereoFrame, table_mask: np.ndarray | None = None
    ) -> PerceptionResult:
        """Estimate depth with Fast-FoundationStereo, then segment (in the colour camera if any).

        With ``overlap_device``, SAM's proposals are computed while depth is estimated.
        """
        rgb = segmentation_image(frame)
        key = ("stereo", frame.left.shape, rgb.shape)
        proposals = self._start_proposals(rgb, key)
        result = self._segment(self.estimate_depth(frame), table_mask, proposals)
        result.debug["stereo_left"] = frame.left
        self._frame_done(key)
        return result

    def estimate_depth(self, frame: StereoFrame) -> RGBDFrame:
        """Stereo depth as an RGB-D frame: registered into the colour camera when there is one."""
        depth_left = self.depth_estimator.estimate(frame)
        left_intrinsics = frame.calibration.intrinsics
        if not frame.has_color_camera:
            return RGBDFrame(segmentation_image(frame), depth_left, left_intrinsics)
        depth = self.registrar(
            depth_left, left_intrinsics, frame.color_intrinsics, frame.color_from_left
        )
        return RGBDFrame(segmentation_image(frame), depth, frame.color_intrinsics)

    def _start_proposals(self, rgb: np.ndarray, key: tuple) -> Future[InstanceMasks] | None:
        return self._background.start(rgb, key) if self._background is not None else None

    def _frame_done(self, key: tuple) -> None:
        if self._background is not None:
            self._background.frame_done(key)

    def _segment(
        self,
        frame: RGBDFrame,
        table_mask: np.ndarray | None,
        proposals: Future[InstanceMasks] | None,
    ) -> PerceptionResult:
        if proposals is None:
            segmentation = self.segmenter.segment(frame.rgb, frame.depth, table_mask)
        else:
            segmentation = self.segmenter.segment(
                frame.rgb, frame.depth, table_mask, proposals=proposals
            )
        cloud = self.cloud_builder.build(
            frame.rgb, frame.depth, frame.intrinsics, segmentation.masks
        )
        return PerceptionResult(
            frame.rgb, frame.depth, frame.intrinsics, segmentation.masks, cloud, segmentation.debug
        )


def segmentation_image(frame: StereoFrame) -> np.ndarray:
    """The image a stereo frame is segmented in: the colour image, else the left image."""
    return frame.color if frame.has_color_camera else frame.left_as_rgb()


def is_cuda(device: str) -> bool:
    return str(device).startswith("cuda")


def load_config(config: PipelineConfig | str | Path | None) -> PipelineConfig:
    if config is None:
        return PipelineConfig()
    if isinstance(config, PipelineConfig):
        return config
    return PipelineConfig.from_yaml(config)


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and torch (does not force deterministic cuDNN kernels)."""
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
