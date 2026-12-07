import numpy as np

from ll4ma_perception.fileio.images import load_labels
from ll4ma_perception.fileio.result_writer import save_result
from ll4ma_perception.geometry import PointCloudBuilder
from ll4ma_perception.structures import PerceptionResult, SegmentedPointCloud


def test_writes_all_outputs(tmp_path, scene, intrinsics):
    rgb, depth, masks = scene
    cloud = PointCloudBuilder().build(rgb, depth, intrinsics, masks)
    result = PerceptionResult(rgb, depth, intrinsics, masks, cloud)
    out = save_result(result, tmp_path / "out")
    for name in ("labels.png", "overlay.png", "depth.png", "cloud.ply", "debug.png"):
        assert (out / name).exists()
    np.testing.assert_array_equal(load_labels(out / "labels.png"), result.label_image)
    assert len(SegmentedPointCloud.load_ply(out / "cloud.ply")) == len(cloud)
