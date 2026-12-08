from ll4ma_perception.config import PipelineConfig
from ll4ma_perception.weights import REGISTRY, HuggingFaceSource


def test_every_configured_weight_is_registered():
    cfg = PipelineConfig()
    for name in (
        cfg.sam.sam1_weights,
        cfg.sam.sam2_weights,
        cfg.sam.fastsam_weights,
        cfg.segmentation.quber_weights,
        cfg.segmentation.lmffnet_weights,
        cfg.stereo.weights,
    ):
        assert name in REGISTRY


def test_default_checkpoints_are_pinned():
    for name in ("quber", "lmffnet", "sam_vit_h", "ffs_23-36-37", "ffs_20-26-39", "ffs_20-30-48"):
        assert REGISTRY[name].sha256, name


def test_fastsam_checkpoints_are_pinned():
    for name in ("fastsam_s", "fastsam_x"):
        assert REGISTRY[name].sha256, name


def test_ffs_runs_have_distinct_local_names():
    names = [REGISTRY[n].source.local_name for n in REGISTRY if n.startswith("ffs_")]
    assert len(set(names)) == len(names)
    assert REGISTRY["ffs_23-36-37"].source.local_name == "23-36-37/model_best_bp2_serialize.pth"


def test_lab_weights_come_from_ll4ma_hf():
    for name in ("quber", "lmffnet", "ffs_23-36-37"):
        source = REGISTRY[name].source
        assert isinstance(source, HuggingFaceSource) and source.repo_id.startswith("ll4ma-lab/")


def test_names_match_keys():
    assert all(spec.name == name for name, spec in REGISTRY.items())


def test_lab_weights_are_pinned_to_a_commit():
    for name in ("quber", "lmffnet", "ffs_23-36-37", "ffs_20-26-39", "ffs_20-30-48"):
        revision = REGISTRY[name].source.revision
        assert revision and len(revision) == 40, name
