"""Real models on real images. Needs a CUDA GPU and downloaded weights; skipped otherwise.

Uses the Fast-FoundationStereo demo pair (available when the FFS fork is installed editable,
as in the perception_stack checkout) and, if present, a RealSense capture made with
``realsense-demo --save tests/data/sample_bundle --frames 1`` (only its ``*/bundle`` folder is
used; the ``*/result`` folder is ignored by git).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from ll4ma_perception import PerceptionPipeline, PipelineConfig, StereoFrame
from ll4ma_perception.fileio.calibration import load_ffs_k_txt
from ll4ma_perception.fileio.frame_bundle import FrameBundle
from ll4ma_perception.fileio.images import load_rgb

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

SAMPLE_BUNDLE = Path(__file__).parents[1] / "data" / "sample_bundle"
SEGMENTATION_WEIGHTS = ("quber", "lmffnet", "sam_vit_h")
STEREO_WEIGHTS = ("ffs_23-36-37",)


@pytest.fixture(scope="module")
def ffs_demo_frame() -> StereoFrame:
    import fast_foundation_stereo

    demo = Path(fast_foundation_stereo.__file__).resolve().parents[1] / "demo_data"
    if not (demo / "left.png").exists():
        pytest.skip("Fast-FoundationStereo demo_data not found (non-editable install)")
    left, right = load_rgb(demo / "left.png"), load_rgb(demo / "right.png")
    calibration = load_ffs_k_txt(demo / "K.txt", left.shape[1], left.shape[0])
    return StereoFrame(left, right, calibration)


@pytest.fixture(scope="module")
def pipeline() -> PerceptionPipeline:
    from ll4ma_perception.weights import WeightStore

    store = WeightStore()
    missing = [n for n in SEGMENTATION_WEIGHTS + STEREO_WEIGHTS if not store.available(n)]
    if missing:
        pytest.skip(f"weights not downloaded: {missing}")
    return PerceptionPipeline.from_config(PipelineConfig(), store)


def test_stereo_depth_is_plausible(pipeline, ffs_demo_frame):
    depth = pipeline.depth_estimator.estimate(ffs_demo_frame)
    valid = depth > 0
    assert depth.shape == ffs_demo_frame.left.shape[:2]
    assert valid.mean() > 0.5
    assert 0.2 < float(np.median(depth[valid])) < 10.0


def test_full_stereo_pipeline(pipeline, ffs_demo_frame):
    start = time.perf_counter()
    result = pipeline.segment_stereo(ffs_demo_frame)
    elapsed = time.perf_counter() - start
    print(f"\n{result.num_objects} objects, {len(result.pointcloud)} points, {elapsed:.2f} s")
    assert result.masks.is_disjoint()
    assert (result.masks.height, result.masks.width) == ffs_demo_frame.left.shape[:2]
    assert set(result.pointcloud.object_ids) <= set(range(1, result.num_objects + 1))
    assert np.isfinite(result.pointcloud.points).all()


def find_sample_bundle(root: Path) -> Path | None:
    """``root`` itself if it is a bundle, else the first ``root/*/bundle`` (``--save`` layout)."""
    if (root / "calibration.yaml").exists():
        return root
    found = sorted(p.parent for p in root.glob("*/bundle/calibration.yaml"))
    return found[0] if found else None


def test_sample_bundle(pipeline):
    path = find_sample_bundle(SAMPLE_BUNDLE)
    if path is None:
        pytest.skip("no tests/data/sample_bundle (realsense-demo --save tests/data/sample_bundle)")
    bundle = FrameBundle.load(path)
    result = pipeline.segment_stereo(bundle.to_stereo_frame())
    assert result.num_objects > 0 and result.masks.is_disjoint()
