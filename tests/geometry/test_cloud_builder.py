import numpy as np
import pytest

from ll4ma_perception.config import PointCloudConfig
from ll4ma_perception.geometry import PointCloudBuilder
from ll4ma_perception.structures import InstanceMasks


def test_points_labels_and_colours_line_up(scene, intrinsics):
    rgb, depth, masks = scene
    cloud = PointCloudBuilder(mask_erosion_px=0).build(rgb, depth, intrinsics, masks)
    assert cloud.object_ids == [1, 2]
    assert len(cloud.object(1)) == masks.areas[0] and len(cloud.object(2)) == masks.areas[1]
    np.testing.assert_allclose(cloud.object(1).points[:, 2], 0.6)
    assert (cloud.object(1).colors == (200, 30, 30)).all()
    u, v = cloud.pixels[0]
    assert depth[v, u] == pytest.approx(cloud.points[0, 2])


def test_erosion_shrinks_objects(scene, intrinsics):
    rgb, depth, masks = scene
    cloud = PointCloudBuilder(mask_erosion_px=2).build(rgb, depth, intrinsics, masks)
    assert len(cloud.object(1)) == (100 - 4) * (120 - 4)


def test_depth_range_and_invalid_depth(scene, intrinsics):
    rgb, depth, masks = scene
    depth = depth.copy()
    depth[100:150, 100:220] = 0  # half of object 1 has no depth
    cloud = PointCloudBuilder(mask_erosion_px=0, max_depth=0.65).build(
        rgb, depth, intrinsics, masks
    )
    assert len(cloud.object(1)) == 50 * 120
    assert len(cloud.object(2)) == 0  # 0.7 m is beyond max_depth


def test_background_optional(scene, intrinsics):
    rgb, depth, masks = scene
    with_bg = PointCloudBuilder(include_background=True).build(rgb, depth, intrinsics, masks)
    assert len(with_bg) == depth.size and 0 in set(with_bg.labels.tolist())


def test_depth_outlier_removal(scene, intrinsics):
    rgb, depth, masks = scene
    depth = depth.copy()
    depth[150, 150] = 1.5  # one flying pixel on object 1
    builder = PointCloudBuilder(mask_erosion_px=0, depth_outlier_mad=3.0)
    cloud = builder.build(rgb, depth, intrinsics, masks)
    assert cloud.object(1).points[:, 2].max() == pytest.approx(0.6)


def test_from_config():
    builder = PointCloudBuilder.from_config(PointCloudConfig(mask_erosion_px=5, max_depth=1.0))
    assert builder.mask_erosion_px == 5 and builder.max_depth == 1.0


def test_no_masks(intrinsics):
    rgb = np.zeros((480, 640, 3), np.uint8)
    cloud = PointCloudBuilder().build(
        rgb, np.ones((480, 640)), intrinsics, InstanceMasks.empty(480, 640)
    )
    assert len(cloud) == 0
