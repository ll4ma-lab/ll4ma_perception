"""Minimal binary PLY reader/writer for :class:`SegmentedPointCloud` (no open3d needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..structures.pointcloud import SegmentedPointCloud

_VERTEX_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("label", "<i4"),
    ]
)
_PLY_TYPES = {"<f4": "float", "u1": "uchar", "<i4": "int"}


def _header(num_points: int) -> bytes:
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {num_points}"]
    for name in _VERTEX_DTYPE.names:
        lines.append(f"property {_PLY_TYPES[_VERTEX_DTYPE[name].str.replace('|', '')]} {name}")
    lines.append("end_header")
    return ("\n".join(lines) + "\n").encode("ascii")


def write_ply(path: str | Path, cloud: SegmentedPointCloud) -> None:
    """Write ``x y z red green blue label`` per point."""
    vertices = np.empty(len(cloud), dtype=_VERTEX_DTYPE)
    for i, axis in enumerate("xyz"):
        vertices[axis] = cloud.points[:, i]
    for i, channel in enumerate(("red", "green", "blue")):
        vertices[channel] = cloud.colors[:, i]
    vertices["label"] = cloud.labels
    with open(path, "wb") as f:
        f.write(_header(len(cloud)))
        f.write(vertices.tobytes())


def read_ply(path: str | Path) -> SegmentedPointCloud:
    """Read a file written by :func:`write_ply`."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii")
    num_points = int(
        next(ln for ln in header.splitlines() if ln.startswith("element vertex")).split()[-1]
    )
    if header != _header(num_points).decode("ascii"):
        raise ValueError(f"{path} was not written by ll4ma_perception.fileio.ply.write_ply")
    vertices = np.frombuffer(data[end:], dtype=_VERTEX_DTYPE, count=num_points)
    points = np.stack([vertices[a] for a in "xyz"], axis=1)
    colors = np.stack([vertices[c] for c in ("red", "green", "blue")], axis=1)
    pixels = np.full((num_points, 2), -1, dtype=np.int32)
    return SegmentedPointCloud(points, colors, vertices["label"], pixels)
