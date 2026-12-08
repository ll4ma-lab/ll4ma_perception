"""SAM 1's small-region cleanup, with the per-mask OpenCV work spread over threads."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np


class SmallRegionCleaner:
    """Same result as ``SamAutomaticMaskGenerator.postprocess_small_regions``.

    In each mask, holes and then islands smaller than ``min_area`` pixels are removed. Masks
    that changed are scored 0 and unchanged ones 1, and box NMS then drops duplicates, preferring
    unchanged masks. OpenCV releases Python's lock, so the masks are cleaned in parallel.
    """

    def __init__(self, min_area: int, nms_thresh: float, threads: int | None = None) -> None:
        self.min_area = min_area
        self.nms_thresh = nms_thresh
        self._pool = ThreadPoolExecutor(threads or min(8, os.cpu_count() or 1))

    def clean_one(self, mask: np.ndarray) -> tuple[np.ndarray, bool]:
        """The cleaned mask, and whether it was already clean."""
        from segment_anything.utils.amg import remove_small_regions

        mask, filled = remove_small_regions(mask, self.min_area, mode="holes")
        mask, trimmed = remove_small_regions(mask, self.min_area, mode="islands")
        return mask, not (filled or trimmed)

    def __call__(self, masks: Any) -> Any:
        """(N, H, W) bool tensor in, cleaned and deduplicated (M, H, W) bool CPU tensor out."""
        import torch
        from segment_anything.utils.amg import batched_mask_to_box
        from torchvision.ops.boxes import batched_nms

        if len(masks) == 0:
            return masks.cpu()
        results = list(self._pool.map(self.clean_one, masks.cpu().numpy()))
        cleaned = torch.as_tensor(np.stack([mask for mask, _ in results]))
        scores = torch.as_tensor([float(unchanged) for _, unchanged in results])
        boxes = batched_mask_to_box(cleaned)
        keep = batched_nms(
            boxes.float(), scores, torch.zeros_like(boxes[:, 0]), iou_threshold=self.nms_thresh
        )
        return cleaned[keep]
