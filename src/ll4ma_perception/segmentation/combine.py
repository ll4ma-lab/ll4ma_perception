"""Combine SAM's mask outlines with QuBER's object grouping (port of quber_plus_sam)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..structures.masks import InstanceMasks
from ..torch_utils import to_device


class MaskCombiner:
    """One mask per QuBER object, drawn with SAM's boundaries.

    Each SAM mask joins the QuBER object it overlaps most, if at least ``min_overlap`` of the
    SAM mask lies inside that object or it covers at least ``min_overlap`` of the object. An
    object's mask is the union of its SAM masks; objects without one keep their QuBER mask.
    Pixels claimed by several objects go to the smallest. Objects left empty are dropped, so
    the result is disjoint, in QuBER order, without gaps.

    Runs with torch on ``device``.
    """

    def __init__(self, min_overlap: float = 0.5, device: str = "cpu") -> None:
        self.min_overlap = min_overlap
        self.device = device

    def assign(self, sam: InstanceMasks, quber: InstanceMasks) -> np.ndarray:
        """For each SAM mask, the index of the QuBER object it joins, or -1."""
        if len(sam) == 0 or len(quber) == 0:
            return np.full(len(sam), -1, dtype=int)
        return self._assign(self._flat(sam), self._flat(quber)).cpu().numpy()

    def __call__(self, sam: InstanceMasks, quber: InstanceMasks) -> InstanceMasks:
        import torch

        if len(quber) == 0:
            return quber
        Q = self._flat(quber)
        combined = torch.zeros_like(Q)
        if len(sam):
            S = self._flat(sam)
            owner = self._assign(S, Q)
            joins = owner[:, None] == torch.arange(len(quber), device=Q.device)[None]
            # Union of each object's SAM masks; the counts are small integers, exact in float32.
            combined = (joins.T.float() @ S.float()) > 0
        empty = ~combined.any(1)
        combined[empty] = Q[empty]
        disjoint = self._make_disjoint(combined).reshape(len(quber), quber.height, quber.width)
        return InstanceMasks(disjoint.cpu().numpy()).drop_empty()

    def _flat(self, masks: InstanceMasks) -> Any:
        return to_device(masks.data, self.device).flatten(1)

    def _assign(self, S: Any, Q: Any) -> Any:
        """``assign`` on (N, P) bool tensors. Pixel counts stay exact in float32 (< 2**24)."""
        import torch

        S, Q = S.float(), Q.float()
        inter = S @ Q.T  # 0/1 inputs are exact even with TF32; sums are float32 adds
        sam_inside = inter / S.sum(1)[:, None].clamp(min=1)
        quber_covered = inter / Q.sum(1)[None, :].clamp(min=1)
        best = inter.argmax(1)  # first maximum, as numpy
        rows = torch.arange(len(S), device=S.device)
        ok = (sam_inside[rows, best] >= self.min_overlap) | (
            quber_covered[rows, best] >= self.min_overlap
        )
        return torch.where(ok, best, -1)

    @staticmethod
    def _make_disjoint(masks: Any) -> Any:
        """Each pixel to its smallest mask (ties: the later one), as painting the masks from
        largest to smallest would."""
        import torch

        n = len(masks)
        order = torch.argsort(-masks.sum(1), stable=True)  # painting order: largest first
        rank = torch.empty_like(order)
        rank[order] = torch.arange(n, device=masks.device)
        ranks = (rank + 1).to(torch.int16 if n < 2**15 else torch.int32)[:, None]
        painted = torch.where(masks, ranks, 0).amax(0).long()  # 0: no mask
        winner = torch.where(painted > 0, order[(painted - 1).clamp(min=0)], -1)
        return winner[None] == torch.arange(n, device=masks.device)[:, None]
