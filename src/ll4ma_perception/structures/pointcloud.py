"""A point cloud where every point carries an object label."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import RigidTransform

BACKGROUND_LABEL = 0


@dataclass
class SegmentedPointCloud:
    """Points in metres with per-point colour, object label and source pixel.

    ``points`` (N, 3) float32, ``colors`` (N, 3) uint8 RGB, ``labels`` (N,) int32 where
    ``0`` is background and ``1..K`` are objects, ``pixels`` (N, 2) int32 as ``(u, v)``.
    """

    points: np.ndarray
    colors: np.ndarray
    labels: np.ndarray
    pixels: np.ndarray

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float32).reshape(-1, 3)
        self.colors = np.asarray(self.colors, dtype=np.uint8).reshape(-1, 3)
        self.labels = np.asarray(self.labels, dtype=np.int32).reshape(-1)
        self.pixels = np.asarray(self.pixels, dtype=np.int32).reshape(-1, 2)
        n = len(self.points)
        if not (len(self.colors) == len(self.labels) == len(self.pixels) == n):
            raise ValueError("points, colors, labels and pixels must have the same length")

    @classmethod
    def empty(cls) -> SegmentedPointCloud:
        return cls(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros((0, 2)))

    def __len__(self) -> int:
        return len(self.points)

    @property
    def object_ids(self) -> list[int]:
        """Sorted labels of the objects present (background excluded)."""
        return [int(i) for i in np.unique(self.labels) if i != BACKGROUND_LABEL]

    @property
    def num_objects(self) -> int:
        return len(self.object_ids)

    def subset(self, keep: np.ndarray) -> SegmentedPointCloud:
        """Points where the boolean array ``keep`` is True (or at the given indices)."""
        return SegmentedPointCloud(
            self.points[keep], self.colors[keep], self.labels[keep], self.pixels[keep]
        )

    def object(self, label: int) -> SegmentedPointCloud:
        """The points of one object."""
        return self.subset(self.labels == label)

    def objects(self) -> dict[int, SegmentedPointCloud]:
        """Every object's points, keyed by label."""
        return {label: self.object(label) for label in self.object_ids}

    def without_background(self) -> SegmentedPointCloud:
        return self.subset(self.labels != BACKGROUND_LABEL)

    def centroids(self) -> dict[int, np.ndarray]:
        """Mean point of every object."""
        return {label: cloud.points.mean(axis=0) for label, cloud in self.objects().items()}

    def transformed(self, transform: RigidTransform) -> SegmentedPointCloud:
        """The same cloud in another frame, e.g. ``cloud.transformed(base_from_camera)``."""
        return SegmentedPointCloud(
            transform.apply(self.points), self.colors, self.labels, self.pixels
        )

    def to_open3d(self):
        """An ``open3d.geometry.PointCloud`` (needs the ``viz`` extra). Labels are not kept."""
        import open3d as o3d

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(self.points.astype(np.float64))
        cloud.colors = o3d.utility.Vector3dVector(self.colors.astype(np.float64) / 255.0)
        return cloud

    def save_ply(self, path: str | Path) -> None:
        """Write a binary PLY with ``x y z red green blue label`` per point."""
        from ..fileio.ply import write_ply

        write_ply(path, self)

    @classmethod
    def load_ply(cls, path: str | Path) -> SegmentedPointCloud:
        """Read a PLY written by :meth:`save_ply` (pixels are not stored and come back as -1)."""
        from ..fileio.ply import read_ply

        return read_ply(path)
