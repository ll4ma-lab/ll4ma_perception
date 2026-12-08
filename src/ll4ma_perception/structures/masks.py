"""A stack of instance masks with conversions to and from label images."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import cv2
import numpy as np


class InstanceMasks:
    """``N`` boolean masks of size ``H`` x ``W``, stored as an ``(N, H, W)`` array."""

    def __init__(self, masks: np.ndarray) -> None:
        masks = np.asarray(masks)
        if masks.ndim != 3:
            raise ValueError(f"masks must be (N, H, W), got shape {masks.shape}")
        # C order: masks from SAM's own generators arrive transposed, which slows every later
        # numpy operation on them (docs/speedups.md, item 4).
        self._masks = np.ascontiguousarray(masks, dtype=bool)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def empty(cls, height: int, width: int) -> InstanceMasks:
        return cls(np.zeros((0, height, width), dtype=bool))

    @classmethod
    def from_list(cls, masks: Sequence[np.ndarray], height: int, width: int) -> InstanceMasks:
        if len(masks) == 0:
            return cls.empty(height, width)
        return cls(np.stack([np.asarray(m, dtype=bool) for m in masks]))

    @classmethod
    def from_label_image(cls, labels: np.ndarray) -> InstanceMasks:
        """One mask per distinct non-zero label, in increasing label order."""
        ids = np.unique(labels)
        ids = ids[ids != 0]
        return cls.from_list([labels == i for i in ids], *labels.shape)

    # ------------------------------------------------------------------ properties
    @property
    def data(self) -> np.ndarray:
        return self._masks

    @property
    def height(self) -> int:
        return self._masks.shape[1]

    @property
    def width(self) -> int:
        return self._masks.shape[2]

    @property
    def areas(self) -> np.ndarray:
        """Pixel count of each mask."""
        return self._masks.reshape(len(self), self.height * self.width).sum(axis=1)

    def __len__(self) -> int:
        return self._masks.shape[0]

    def __getitem__(self, index: int) -> np.ndarray:
        return self._masks[index]

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self._masks)

    def __repr__(self) -> str:
        return f"InstanceMasks(n={len(self)}, height={self.height}, width={self.width})"

    # ------------------------------------------------------------------ operations
    def union(self) -> np.ndarray:
        return self._masks.any(axis=0) if len(self) else np.zeros((self.height, self.width), bool)

    def is_disjoint(self) -> bool:
        return bool((self._masks.sum(axis=0) <= 1).all())

    def select(self, keep: np.ndarray | Sequence[int] | Sequence[bool]) -> InstanceMasks:
        """Masks at the given indices, or where a boolean array is True."""
        keep = np.asarray(keep)
        if keep.dtype == bool:
            keep = np.flatnonzero(keep)
        return InstanceMasks(self._masks[keep.astype(int)].reshape(-1, self.height, self.width))

    def drop_empty(self) -> InstanceMasks:
        return self.select(self.areas > 0)

    def resized(self, width: int, height: int) -> InstanceMasks:
        """Nearest-neighbour resize of every mask."""
        if (width, height) == (self.width, self.height):
            return InstanceMasks(self._masks.copy())
        resized = [
            cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
            for m in self._masks
        ]
        return InstanceMasks.from_list(resized, height, width)

    def to_label_image(self, dtype: type = np.uint16) -> np.ndarray:
        """Label image with mask ``i`` painted as ``i + 1`` (0 = background; later masks win)."""
        labels = np.zeros((self.height, self.width), dtype=dtype)
        for i, mask in enumerate(self._masks):
            labels[mask] = i + 1
        return labels
