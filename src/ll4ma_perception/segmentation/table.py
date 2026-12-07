"""Keep only objects that sit on a given table region."""

from __future__ import annotations

import numpy as np

from ..structures.masks import InstanceMasks


class TableFilter:
    """Keep masks with at least ``min_fraction`` of their pixels on the table (reference: 0.5)."""

    def __init__(self, min_fraction: float = 0.5) -> None:
        self.min_fraction = min_fraction

    def __call__(self, masks: InstanceMasks, table: np.ndarray) -> InstanceMasks:
        table = np.asarray(table).astype(bool)
        if table.shape != (masks.height, masks.width):
            raise ValueError(
                f"table mask {table.shape} must match masks {masks.height, masks.width}"
            )
        if len(masks) == 0:
            return masks
        on_table = (masks.data & table[None]).reshape(len(masks), -1).sum(axis=1)
        keep = (masks.areas > 0) & (on_table >= self.min_fraction * masks.areas)
        return masks.select(keep)
