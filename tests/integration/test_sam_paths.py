"""The fast SAM paths against SAM's own code, on the sample bundle's colour image.

Needs a CUDA GPU, the SAM weights and ``tests/data/sample_bundle``; skipped otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest

from ll4ma_perception import PerceptionPipeline, PipelineConfig
from ll4ma_perception.config import SamConfig

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

BACKENDS = {
    "sam1": ("sam1_weights", "ll4ma_perception.segmentation.sam1", "Sam1Proposer"),
    "sam2": ("sam2_weights", "ll4ma_perception.segmentation.sam2", "Sam2Proposer"),
}
EXACT = dict(precision="fp32", compile=False)


@pytest.fixture
def no_tf32():
    import torch

    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = before


def proposer(backend: str, cfg: SamConfig, require_weights):
    import importlib

    weights_field, module, name = BACKENDS[backend]
    weights = getattr(cfg, weights_field)
    store = require_weights(weights)
    cls = getattr(importlib.import_module(module), name)
    return cls.from_config(cfg, store.resolve(weights), "cuda")


def best_ious(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each mask in ``a``, its best IoU with a mask in ``b``."""
    a2 = a.reshape(len(a), -1).astype(np.float32)
    b2 = b.reshape(len(b), -1).astype(np.float32)
    inter = a2 @ b2.T
    union = a2.sum(1)[:, None] + b2.sum(1)[None] - inter
    return (inter / np.maximum(union, 1)).max(1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_our_generator_matches_sams_own(backend, sample_bundle, require_weights, no_tf32):
    """Same model, same settings: our GPU generator gives SAM's masks, bit for bit."""
    theirs = proposer(backend, SamConfig(mask_generator="sam", **EXACT), require_weights)
    expected = theirs.propose(sample_bundle.color).data
    del theirs
    ours = proposer(backend, SamConfig(mask_generator="gpu", **EXACT), require_weights)
    got = ours.propose(sample_bundle.color).data
    assert len(expected) > 0
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fast_default_matches_reference_path(backend, sample_bundle, require_weights, no_tf32):
    """fp16, compiled, TF32 and our generator: the same proposals, each at IoU >= 0.99."""
    reference = proposer(backend, SamConfig(mask_generator="sam", **EXACT), require_weights)
    expected = reference.propose(sample_bundle.color).data
    del reference
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    fast = proposer(backend, SamConfig(), require_weights)
    got = fast.propose(sample_bundle.color).data
    assert len(got) == len(expected) > 0
    assert best_ious(expected, got).min() >= 0.99
    assert best_ious(got, expected).min() >= 0.99


def test_sam2_backend_end_to_end(sample_bundle, require_weights):
    cfg = PipelineConfig(sam=SamConfig(backend="sam2"))
    store = require_weights(cfg.sam.sam2_weights, "quber", "lmffnet", "ffs_23-36-37")
    pipeline = PerceptionPipeline.from_config(cfg, store)
    result = pipeline.segment_stereo(sample_bundle.to_stereo_frame())
    assert result.num_objects > 0 and result.masks.is_disjoint()


def test_fastsam_backend_end_to_end(sample_bundle, require_weights):
    pytest.importorskip("ultralytics")
    cfg = PipelineConfig(sam=SamConfig(backend="fastsam"))
    store = require_weights(cfg.sam.fastsam_weights, "quber", "lmffnet", "ffs_23-36-37")
    pipeline = PerceptionPipeline.from_config(cfg, store)
    frame = sample_bundle.to_stereo_frame()
    first = pipeline.segment_stereo(frame)  # proposals on the main thread
    second = pipeline.segment_stereo(frame)  # proposals in the background thread, overlapped
    assert first.num_objects > 0 and first.masks.is_disjoint()
    np.testing.assert_array_equal(first.debug["proposals"].data, second.debug["proposals"].data)
