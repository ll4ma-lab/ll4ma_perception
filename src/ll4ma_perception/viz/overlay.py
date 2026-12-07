"""Draw masks on images, and a debug grid of the pipeline's stages."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from ..structures.masks import InstanceMasks
from ..structures.result import PerceptionResult


def label_colors(count: int) -> np.ndarray:
    """``count + 1`` distinct RGB colours (uint8); index 0 (background) is black."""
    colors = np.zeros((count + 1, 3), dtype=np.uint8)
    for i in range(1, count + 1):
        hue = (i * 0.618033988749895) % 1.0  # golden-ratio steps keep neighbours distinct
        colors[i] = np.array(colorsys.hsv_to_rgb(hue, 0.75, 1.0)) * 255
    return colors


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    """RGB image of a label image."""
    return label_colors(int(labels.max()))[labels]


def overlay_masks(rgb: np.ndarray, masks: InstanceMasks, alpha: float = 0.5) -> np.ndarray:
    """Masks blended over ``rgb`` with white outlines."""
    labels = masks.to_label_image().astype(np.int64)
    color = colorize_labels(labels)
    out = rgb.copy()
    fg = labels > 0
    out[fg] = (alpha * color[fg] + (1 - alpha) * rgb[fg]).astype(np.uint8)
    for mask in masks:
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
    return out


def depth_to_color(depth: np.ndarray, max_depth: float | None = None) -> np.ndarray:
    """Turbo-colormapped depth (RGB), invalid pixels black."""
    valid = depth > 0
    max_depth = max_depth or (float(np.percentile(depth[valid], 99)) if valid.any() else 1.0)
    scaled = np.clip(depth / max_depth * 255, 0, 255).astype(np.uint8)
    color = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    color[~valid] = 0
    return color


def _tile(image: np.ndarray, title: str, size: tuple[int, int]) -> np.ndarray:
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    tile = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    cv2.putText(tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return tile


def debug_grid(result: PerceptionResult, tile_size: tuple[int, int] = (640, 480)) -> np.ndarray:
    """2x3 grid: colour, depth, foreground, SAM proposals, QuBER masks, final result."""
    debug = result.debug
    rgb_w = debug.get("rgb", result.rgb)
    tiles = [
        _tile(result.rgb, "colour", tile_size),
        _tile(depth_to_color(result.depth), "depth", tile_size),
    ]
    if "foreground" in debug:
        fg = rgb_w.copy()
        fg[debug["foreground"]] = (0.5 * fg[debug["foreground"]] + [0, 127, 0]).astype(np.uint8)
        tiles.append(_tile(fg, "foreground (LMFFNet)", tile_size))
    for key, title in (("proposals", "SAM proposals"), ("refined_masks", "QuBER")):
        if key in debug:
            tiles.append(_tile(overlay_masks(rgb_w, debug[key]), title, tile_size))
    tiles.append(
        _tile(overlay_masks(result.rgb, result.masks), f"result: {len(result.masks)}", tile_size)
    )
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
    return np.vstack(rows)
