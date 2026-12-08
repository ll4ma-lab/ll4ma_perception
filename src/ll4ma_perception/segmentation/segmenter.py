"""The full SAM + LMFFNet + QuBER instance segmentation, on one RGB-D image."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config.schema import PipelineConfig
from ..preprocessing import DepthInpainter, DepthNormalizer, ImageResizer
from ..structures.masks import InstanceMasks
from ..weights.store import WeightStore
from .base import ForegroundSegmenter, MaskProposer, MaskRefiner
from .combine import MaskCombiner
from .fg_filter import ForegroundFilter
from .table import TableFilter


@dataclass
class SegmentationOutput:
    """Final masks at the input resolution, plus working-resolution intermediates in ``debug``."""

    masks: InstanceMasks
    debug: dict[str, Any] = field(default_factory=dict)


class InstanceSegmenter:
    """proposals -> foreground filter -> QuBER refinement -> combine -> (table filter).

    Each stage is injected, so any of them can be replaced (e.g. SAM2 instead of SAM) or stubbed.
    """

    def __init__(
        self,
        proposer: MaskProposer,
        foreground: ForegroundSegmenter,
        refiner: MaskRefiner,
        fg_filter: ForegroundFilter | None = None,
        combiner: MaskCombiner | None = None,
        table_filter: TableFilter | None = None,
        resizer: ImageResizer | None = None,
        normalizer: DepthNormalizer | None = None,
        inpainter: DepthInpainter | None = None,
    ) -> None:
        self.proposer = proposer
        self.foreground = foreground
        self.refiner = refiner
        self.fg_filter = fg_filter or ForegroundFilter()
        self.combiner = combiner or MaskCombiner()
        self.table_filter = table_filter or TableFilter()
        self.resizer = resizer or ImageResizer()
        self.normalizer = normalizer or DepthNormalizer()
        self.inpainter = inpainter or DepthInpainter()

    @classmethod
    def from_config(cls, cfg: PipelineConfig, store: WeightStore) -> InstanceSegmenter:
        """Build the real models (loads weights onto ``cfg.device``)."""
        from .lmffnet import LmffnetForeground
        from .quber import QuberRefiner

        seg = cfg.segmentation
        return cls(
            proposer=build_proposer(cfg, store),
            foreground=LmffnetForeground.from_weights(
                store.resolve(seg.lmffnet_weights), cfg.device
            ),
            refiner=QuberRefiner.from_weights(
                store.resolve(seg.quber_weights), cfg.device, seg.quber_config
            ),
            fg_filter=ForegroundFilter(seg.foreground_overlap, cfg.device),
            combiner=MaskCombiner(seg.combine_overlap, cfg.device),
            table_filter=TableFilter(seg.table_overlap),
            resizer=ImageResizer(seg.working_width, seg.working_height),
            normalizer=DepthNormalizer(seg.depth_min_mm, seg.depth_max_mm),
        )

    def preprocess(self, rgb: np.ndarray, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Working-resolution RGB and normalized, inpainted 3-channel depth (reference order:
        normalize at full resolution, nearest resize, then inpaint)."""
        depth_u8 = self.inpainter(self.resizer.nearest(self.normalizer(depth_m)))
        return self.resizer.color(rgb), depth_u8

    def propose(self, rgb: np.ndarray) -> InstanceMasks:
        """The proposals ``segment`` would make for ``rgb``. Needs no depth, so it can run first."""
        return self.proposer.propose(self.resizer.color(rgb))

    def segment(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        table_mask: np.ndarray | None = None,
        proposals: InstanceMasks | Future[InstanceMasks] | None = None,
    ) -> SegmentationOutput:
        """Segment objects in an RGB image (uint8, RGB) with registered depth (metres).

        ``proposals``: from :meth:`propose` on the same ``rgb``, if already made or running.
        """
        if rgb.shape[:2] != depth_m.shape:
            raise ValueError(f"rgb {rgb.shape[:2]} and depth {depth_m.shape} must match")
        height, width = depth_m.shape
        rgb_w, depth_u8 = self.preprocess(rgb, depth_m)
        if proposals is None:
            proposals = self.proposer.propose(rgb_w)
        foreground = self.foreground.segment(rgb_w, depth_u8)
        if isinstance(proposals, Future):
            proposals = proposals.result()
        initial = self.fg_filter(proposals, foreground)
        refined = self.refiner.refine(rgb_w, depth_u8, initial)
        masks = self.combiner(initial, refined.masks)
        if table_mask is not None:
            masks = self.table_filter(masks, self.resizer.nearest(table_mask.astype(np.uint8)) > 0)
        debug = {
            "rgb": rgb_w,
            "depth_u8": depth_u8,
            "proposals": proposals,
            "foreground": foreground,
            "initial_masks": initial,
            "refined_masks": refined.masks,
            "boundary_errors": refined.boundary_errors,
            "combined_masks": masks,
        }
        return SegmentationOutput(masks=masks.resized(width, height), debug=debug)


def build_proposer(cfg: PipelineConfig, store: WeightStore) -> MaskProposer:
    """SAM 1 (reference), SAM 2.1 or FastSAM, as configured by ``cfg.sam.backend``."""
    if cfg.sam.backend == "fastsam":
        from .fastsam import FastSamProposer

        weights = store.resolve(cfg.sam.fastsam_weights)
        return FastSamProposer.from_config(cfg.sam, weights, cfg.device)
    if cfg.sam.backend == "sam2":
        from .sam2 import Sam2Proposer

        return Sam2Proposer.from_config(cfg.sam, store.resolve(cfg.sam.sam2_weights), cfg.device)
    from .sam1 import Sam1Proposer

    return Sam1Proposer.from_config(cfg.sam, store.resolve(cfg.sam.sam1_weights), cfg.device)
