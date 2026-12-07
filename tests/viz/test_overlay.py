import numpy as np

from ll4ma_perception.structures import InstanceMasks, PerceptionResult, SegmentedPointCloud
from ll4ma_perception.viz import colorize_labels, debug_grid, label_colors, overlay_masks
from ll4ma_perception.viz.cloud_viewer import label_colored


def test_label_colors_distinct_and_black_background():
    colors = label_colors(10)
    assert colors.shape == (11, 3) and (colors[0] == 0).all()
    assert len({tuple(c) for c in colors[1:]}) == 10


def test_colorize_labels():
    labels = np.array([[0, 1], [2, 2]])
    out = colorize_labels(labels)
    assert out.shape == (2, 2, 3) and (out[0, 0] == 0).all() and (out[1, 0] == out[1, 1]).all()


def test_overlay_only_changes_masked_pixels(scene):
    rgb, _, masks = scene
    out = overlay_masks(rgb, masks)
    assert out.shape == rgb.shape
    assert (out[0, 0] == rgb[0, 0]).all()


def test_debug_grid_with_and_without_debug(scene, intrinsics):
    rgb, depth, masks = scene
    result = PerceptionResult(rgb, depth, intrinsics, masks, SegmentedPointCloud.empty())
    assert debug_grid(result, (64, 48)).shape == (48, 64 * 3, 3)
    result.debug = {
        "rgb": rgb,
        "foreground": masks.union(),
        "proposals": masks,
        "refined_masks": masks,
    }
    assert debug_grid(result, (64, 48)).shape == (96, 64 * 3, 3)


def test_debug_grid_with_empty_depth(intrinsics):
    rgb = np.zeros((480, 640, 3), np.uint8)
    result = PerceptionResult(
        rgb,
        np.zeros((480, 640), np.float32),
        intrinsics,
        InstanceMasks.empty(480, 640),
        SegmentedPointCloud.empty(),
    )
    assert debug_grid(result, (64, 48)).shape[2] == 3


def test_label_colored_cloud():
    cloud = SegmentedPointCloud(np.zeros((3, 3)), np.zeros((3, 3)), [0, 1, 2], np.zeros((3, 2)))
    colored = label_colored(cloud)
    assert (colored.colors[0] == 0).all() and not (colored.colors[1] == colored.colors[2]).all()
