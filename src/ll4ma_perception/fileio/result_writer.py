"""Write a :class:`PerceptionResult` to a folder."""

from __future__ import annotations

from pathlib import Path

from ..structures.result import PerceptionResult
from .images import save_depth, save_labels, save_rgb


def save_result(result: PerceptionResult, directory: str | Path, debug: bool = True) -> Path:
    """``labels.png`` (16-bit), ``overlay.png``, ``depth.png`` (mm), ``cloud.ply`` and,
    with ``debug``, ``debug.png`` (the stages side by side)."""
    from ..viz.overlay import debug_grid, overlay_masks

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_labels(directory / "labels.png", result.label_image)
    save_rgb(directory / "overlay.png", overlay_masks(result.rgb, result.masks))
    save_depth(directory / "depth.png", result.depth)
    result.pointcloud.save_ply(directory / "cloud.ply")
    if debug:
        save_rgb(directory / "debug.png", debug_grid(result))
    return directory
