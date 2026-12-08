import numpy as np
import pytest

from ll4ma_perception import (
    PerceptionPipeline,
    PipelineConfig,
    RGBDFrame,
    RigidTransform,
    StereoCalibration,
    StereoFrame,
)
from ll4ma_perception.depth import DepthEstimator
from ll4ma_perception.pipeline import load_config, seed_everything
from ll4ma_perception.segmentation import SegmentationOutput


class FakeSegmenter:
    """Returns fixed masks and records what it was given."""

    def __init__(self, masks):
        self.masks, self.calls = masks, []

    def segment(self, rgb, depth, table_mask=None):
        self.calls.append((rgb, depth, table_mask))
        return SegmentationOutput(self.masks, {"stage": "fake"})


class ConstantDepth(DepthEstimator):
    def __init__(self, value=0.7):
        self.value, self.calls = value, 0

    def estimate(self, frame):
        self.calls += 1
        return np.full(frame.left.shape[:2], self.value, np.float32)


@pytest.fixture
def stereo(intrinsics):
    ir = np.full((480, 640), 100, np.uint8)
    return StereoFrame(ir, ir, StereoCalibration(intrinsics, 0.05))


def test_segment_rgbd_builds_cloud(scene, intrinsics):
    rgb, depth, masks = scene
    pipe = PerceptionPipeline(FakeSegmenter(masks))
    result = pipe.segment_rgbd(rgb, depth, intrinsics)
    assert result.num_objects == 2 and result.pointcloud.object_ids == [1, 2]
    assert result.debug == {"stage": "fake"}
    np.testing.assert_array_equal(result.label_image, masks.to_label_image())


def test_segment_dispatches_on_frame_type(scene, intrinsics, stereo):
    rgb, depth, masks = scene
    pipe = PerceptionPipeline(FakeSegmenter(masks), depth_estimator=ConstantDepth())
    assert pipe.segment(RGBDFrame(rgb, depth, intrinsics)).num_objects == 2
    result = pipe.segment(stereo)
    assert "stereo_left" in result.debug


def test_stereo_without_colour_uses_left_image(scene, stereo):
    _, _, masks = scene
    segmenter = FakeSegmenter(masks)
    result = PerceptionPipeline(segmenter, depth_estimator=ConstantDepth(0.7)).segment_stereo(
        stereo
    )
    rgb_in, depth_in, _ = segmenter.calls[0]
    assert rgb_in.shape == (480, 640, 3) and (rgb_in == 100).all()
    np.testing.assert_allclose(depth_in, 0.7)
    np.testing.assert_allclose(result.pointcloud.points[:, 2], 0.7, rtol=1e-6)


def test_stereo_with_colour_registers_depth(scene, intrinsics):
    rgb, _, masks = scene
    ir = np.full((480, 640), 100, np.uint8)
    frame = StereoFrame(
        ir, ir, StereoCalibration(intrinsics, 0.05), rgb, intrinsics, RigidTransform.identity()
    )
    segmenter = FakeSegmenter(masks)
    PerceptionPipeline(segmenter, depth_estimator=ConstantDepth(0.7)).segment_stereo(frame)
    rgb_in, depth_in, _ = segmenter.calls[0]
    assert rgb_in is rgb
    np.testing.assert_allclose(depth_in, 0.7)


def test_depth_estimator_factory_is_lazy_and_called_once(scene, stereo):
    _, _, masks = scene
    built = []

    def factory():
        built.append(1)
        return ConstantDepth()

    pipe = PerceptionPipeline(FakeSegmenter(masks), depth_estimator=factory)
    assert built == []
    pipe.segment_stereo(stereo)
    pipe.segment_stereo(stereo)
    assert built == [1]


def test_no_depth_estimator(scene, stereo):
    _, _, masks = scene
    with pytest.raises(RuntimeError, match="no stereo"):
        PerceptionPipeline(FakeSegmenter(masks)).segment_stereo(stereo)


def test_table_mask_is_passed_through(scene, intrinsics):
    rgb, depth, masks = scene
    segmenter = FakeSegmenter(masks)
    table = np.ones(depth.shape, bool)
    PerceptionPipeline(segmenter).segment_rgbd(rgb, depth, intrinsics, table)
    assert segmenter.calls[0][2] is table


def test_invalid_inputs_are_rejected(scene, intrinsics):
    rgb, depth, masks = scene
    with pytest.raises(ValueError):
        PerceptionPipeline(FakeSegmenter(masks)).segment_rgbd(rgb, depth[:10], intrinsics)


def test_load_config(tmp_path):
    assert load_config(None) == PipelineConfig()
    cfg = PipelineConfig(device="cpu")
    assert load_config(cfg) is cfg
    cfg.to_yaml(tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml") == cfg


def test_seed_everything_is_reproducible():
    pytest.importorskip("torch")
    seed_everything(3)
    a = np.random.rand()
    seed_everything(3)
    assert np.random.rand() == a


class ProposingSegmenter(FakeSegmenter):
    """Also has ``propose``, as InstanceSegmenter: records where proposals were made."""

    def __init__(self, masks):
        super().__init__(masks)
        self.proposed, self.received = [], []

    def propose(self, rgb):
        import threading

        self.proposed.append((rgb, threading.current_thread().name))
        return self.masks

    def segment(self, rgb, depth, table_mask=None, proposals=None):
        self.received.append(None if proposals is None else proposals.result())
        return super().segment(rgb, depth, table_mask)


@pytest.mark.gpu
def test_overlap_from_the_second_frame_of_each_kind(scene, intrinsics):
    rgb, depth, masks = scene
    ir = np.full((480, 640), 100, np.uint8)
    frame = StereoFrame(
        ir, ir, StereoCalibration(intrinsics, 0.05), rgb, intrinsics, RigidTransform.identity()
    )
    segmenter = ProposingSegmenter(masks)
    pipe = PerceptionPipeline(segmenter, depth_estimator=ConstantDepth(), overlap_device="cuda")
    pipe.segment_stereo(frame)  # first stereo frame: in turn (it compiles the models)
    assert segmenter.proposed == [] and segmenter.received == [None]
    result = pipe.segment_stereo(frame)
    ((image, thread),) = segmenter.proposed
    assert image is rgb and thread.startswith("sam-proposals")
    assert segmenter.received[1] is masks and result.num_objects == 2
    pipe.segment_rgbd(rgb, depth, intrinsics)  # first RGB-D frame: in turn again
    assert segmenter.received[2] is None
    pipe.segment_rgbd(rgb, depth, intrinsics)
    assert len(segmenter.proposed) == 2 and segmenter.received[3] is masks


def test_no_overlap_by_default(scene, intrinsics):
    rgb, depth, masks = scene
    segmenter = ProposingSegmenter(masks)
    PerceptionPipeline(segmenter).segment_rgbd(rgb, depth, intrinsics)
    assert segmenter.proposed == [] and segmenter.received == [None]
