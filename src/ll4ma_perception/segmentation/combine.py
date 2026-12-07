"""Combine SAM's mask outlines with QuBER's object grouping (port of quber_plus_sam)."""

from __future__ import annotations

import numpy as np

from ..structures.masks import InstanceMasks


class MaskCombiner:
    """One mask per QuBER object, drawn with SAM's boundaries.

    Each SAM mask joins the QuBER object it overlaps most, if at least ``min_overlap`` of the
    SAM mask lies inside that object or it covers at least ``min_overlap`` of the object. An
    object's mask is the union of its SAM masks; objects without one keep their QuBER mask.
    Pixels claimed by several objects go to the smallest. Objects left empty are dropped, so
    the result is disjoint, in QuBER order, without gaps.
    """

    def __init__(self, min_overlap: float = 0.5) -> None:
        self.min_overlap = min_overlap

    def assign(self, sam: InstanceMasks, quber: InstanceMasks) -> np.ndarray:
        """For each SAM mask, the index of the QuBER object it joins, or -1."""
        if len(sam) == 0 or len(quber) == 0:
            return np.full(len(sam), -1, dtype=int)
        S = sam.data.reshape(len(sam), -1).astype(np.float32)
        Q = quber.data.reshape(len(quber), -1).astype(np.float32)
        inter = S @ Q.T
        sam_inside = inter / np.maximum(S.sum(1)[:, None], 1)
        quber_covered = inter / np.maximum(Q.sum(1)[None, :], 1)
        best = inter.argmax(axis=1)
        rows = np.arange(len(sam))
        ok = (sam_inside[rows, best] >= self.min_overlap) | (
            quber_covered[rows, best] >= self.min_overlap
        )
        return np.where(ok, best, -1)

    def __call__(self, sam: InstanceMasks, quber: InstanceMasks) -> InstanceMasks:
        if len(quber) == 0:
            return quber
        combined = np.zeros_like(quber.data)
        for i, j in enumerate(self.assign(sam, quber)):
            if j >= 0:
                combined[j] |= sam[i]
        for j in range(len(quber)):
            if not combined[j].any():
                combined[j] = quber[j]
        return self._make_disjoint(combined)

    @staticmethod
    def _make_disjoint(masks: np.ndarray) -> InstanceMasks:
        labels = np.zeros(masks.shape[1:], dtype=np.int32)
        for j in np.argsort(-masks.sum(axis=(1, 2)), kind="stable"):  # smallest painted last
            labels[masks[j]] = j + 1
        disjoint = np.stack([labels == j + 1 for j in range(len(masks))])
        return InstanceMasks(disjoint).drop_empty()
