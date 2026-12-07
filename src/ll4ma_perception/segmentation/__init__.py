"""Instance segmentation: SAM proposals, LMFFNet foreground, QuBER refinement, combination."""

from .base import ForegroundSegmenter, MaskProposer, MaskRefiner, RefinementOutput
from .combine import MaskCombiner
from .fg_filter import ForegroundFilter
from .segmenter import InstanceSegmenter, SegmentationOutput, build_proposer
from .table import TableFilter

__all__ = [
    "ForegroundFilter",
    "ForegroundSegmenter",
    "InstanceSegmenter",
    "MaskCombiner",
    "MaskProposer",
    "MaskRefiner",
    "RefinementOutput",
    "SegmentationOutput",
    "TableFilter",
    "build_proposer",
]
