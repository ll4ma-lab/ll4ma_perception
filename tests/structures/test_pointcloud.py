import numpy as np
import pytest

from ll4ma_perception.structures import RigidTransform, SegmentedPointCloud


@pytest.fixture
def cloud():
    points = np.array([[0, 0, 1], [0, 0, 2], [1, 0, 1], [1, 1, 1], [5, 5, 5]], np.float32)
    colors = np.arange(15).reshape(5, 3)
    labels = np.array([1, 1, 2, 2, 0])
    pixels = np.arange(10).reshape(5, 2)
    return SegmentedPointCloud(points, colors, labels, pixels)


def test_dtypes_and_length(cloud):
    assert len(cloud) == 5
    assert cloud.points.dtype == np.float32 and cloud.colors.dtype == np.uint8
    assert cloud.labels.dtype == np.int32 and cloud.pixels.dtype == np.int32


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        SegmentedPointCloud(np.zeros((2, 3)), np.zeros((1, 3)), np.zeros(2), np.zeros((2, 2)))


def test_object_ids_exclude_background(cloud):
    assert cloud.object_ids == [1, 2]
    assert cloud.num_objects == 2


def test_object_and_objects(cloud):
    assert len(cloud.object(1)) == 2
    assert set(cloud.objects()) == {1, 2}
    assert len(cloud.without_background()) == 4


def test_centroids(cloud):
    np.testing.assert_allclose(cloud.centroids()[1], [0, 0, 1.5])


def test_transformed_moves_points_only(cloud):
    moved = cloud.transformed(RigidTransform(np.eye(3), [0, 0, 1]))
    np.testing.assert_allclose(moved.points[:, 2], cloud.points[:, 2] + 1)
    np.testing.assert_array_equal(moved.labels, cloud.labels)


def test_empty():
    empty = SegmentedPointCloud.empty()
    assert len(empty) == 0 and empty.object_ids == []


def test_ply_round_trip(cloud, tmp_path):
    path = tmp_path / "cloud.ply"
    cloud.save_ply(path)
    again = SegmentedPointCloud.load_ply(path)
    np.testing.assert_array_equal(again.points, cloud.points)
    np.testing.assert_array_equal(again.colors, cloud.colors)
    np.testing.assert_array_equal(again.labels, cloud.labels)
    assert (again.pixels == -1).all()


def test_to_open3d(cloud):
    o3d = pytest.importorskip("open3d")
    pcd = cloud.to_open3d()
    assert isinstance(pcd, o3d.geometry.PointCloud) and len(pcd.points) == 5
