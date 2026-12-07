"""Interactive point-cloud view (needs the ``viz`` extra: open3d)."""

from __future__ import annotations

from ..structures.pointcloud import SegmentedPointCloud
from .overlay import label_colors


def label_colored(cloud: SegmentedPointCloud) -> SegmentedPointCloud:
    """The same cloud, coloured by object label."""
    palette = label_colors(int(cloud.labels.max()) if len(cloud) else 0)
    return SegmentedPointCloud(cloud.points, palette[cloud.labels], cloud.labels, cloud.pixels)


def show_pointcloud(
    cloud: SegmentedPointCloud, by_label: bool = True, title: str = "segmented cloud"
) -> None:
    """Open an open3d window (blocks until closed)."""
    import open3d as o3d

    shown = label_colored(cloud) if by_label else cloud
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    o3d.visualization.draw_geometries([shown.to_open3d(), frame], window_name=title)
