"""The numpy versions of stages that now run with torch on the GPU: the oracles for their tests.

Each function is the package's code before the port (docs/speedups.md, items 7, 8, 11, 12),
kept verbatim. QuBER's inputs are checked against QuBER's own ``predict`` and LMFFNet's
against ``build_lmffnet_input``, which stays in the package as the definition.
"""

from __future__ import annotations

import cv2
import numpy as np

from ll4ma_perception.geometry.projection import backproject_pixels, project_points
from ll4ma_perception.structures import CameraIntrinsics, InstanceMasks, RigidTransform


def foreground_filter(
    masks: InstanceMasks, foreground: np.ndarray, min_fraction: float = 0.3
) -> InstanceMasks:
    if len(masks) == 0:
        fractions = np.zeros(0)
    else:
        inside = (
            (masks.data & foreground[None])
            .reshape(len(masks), masks.height * masks.width)
            .sum(axis=1)
        )
        fractions = inside / np.maximum(masks.areas, 1)
    keep = (masks.areas > 0) & (fractions > min_fraction)
    return masks.select(keep)


def combine_assign(sam: InstanceMasks, quber: InstanceMasks, min_overlap: float) -> np.ndarray:
    if len(sam) == 0 or len(quber) == 0:
        return np.full(len(sam), -1, dtype=int)
    S = sam.data.reshape(len(sam), -1).astype(np.float32)
    Q = quber.data.reshape(len(quber), -1).astype(np.float32)
    inter = S @ Q.T
    sam_inside = inter / np.maximum(S.sum(1)[:, None], 1)
    quber_covered = inter / np.maximum(Q.sum(1)[None, :], 1)
    best = inter.argmax(axis=1)
    rows = np.arange(len(sam))
    ok = (sam_inside[rows, best] >= min_overlap) | (quber_covered[rows, best] >= min_overlap)
    return np.where(ok, best, -1)


def combine(sam: InstanceMasks, quber: InstanceMasks, min_overlap: float = 0.5) -> InstanceMasks:
    if len(quber) == 0:
        return quber
    combined = np.zeros_like(quber.data)
    for i, j in enumerate(combine_assign(sam, quber, min_overlap)):
        if j >= 0:
            combined[j] |= sam[i]
    for j in range(len(quber)):
        if not combined[j].any():
            combined[j] = quber[j]
    labels = np.zeros(combined.shape[1:], dtype=np.int32)
    for j in np.argsort(-combined.sum(axis=(1, 2)), kind="stable"):  # smallest painted last
        labels[combined[j]] = j + 1
    disjoint = np.stack([labels == j + 1 for j in range(len(combined))])
    return InstanceMasks(disjoint).drop_empty()


def register_depth(
    depth: np.ndarray,
    source: CameraIntrinsics,
    target: CameraIntrinsics,
    target_from_source: RigidTransform,
    hole_fill_px: int = 1,
) -> np.ndarray:
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    points = target_from_source.apply(backproject_pixels(u, v, depth[v, u], source))
    points = points[points[:, 2] > 0]
    u_t, v_t = project_points(points, target)
    u_t, v_t = np.round(u_t).astype(np.int64), np.round(v_t).astype(np.int64)
    inside = (u_t >= 0) & (u_t < target.width) & (v_t >= 0) & (v_t < target.height)
    registered = np.full((target.height, target.width), np.inf, dtype=np.float32)
    np.minimum.at(registered, (v_t[inside], u_t[inside]), points[inside, 2])
    registered[np.isinf(registered)] = 0
    return fill_holes(registered, hole_fill_px)


def fill_holes(depth: np.ndarray, hole_fill_px: int) -> np.ndarray:
    if hole_fill_px <= 0:
        return depth
    size = 2 * hole_fill_px + 1
    with_inf = np.where(depth > 0, depth, np.inf).astype(np.float32)
    nearest = cv2.erode(
        with_inf,
        np.ones((size, size), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=np.inf,
    )
    filled = np.where((depth == 0) & np.isfinite(nearest), nearest, depth)
    return filled.astype(np.float32)


def inpaint_depth(depth_u8: np.ndarray, kernel_size: int = 3, dilate: bool = True) -> np.ndarray:
    """All three channels inpainted (``DepthInpainter`` now inpaints one when they are equal)."""
    mask = np.all(depth_u8 == 0, axis=2).astype(np.uint8)
    if dilate:
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
    inpainted = cv2.inpaint(depth_u8, mask, kernel_size, cv2.INPAINT_TELEA)
    return np.where(depth_u8 == 0, inpainted, depth_u8)
