from importlib.resources import files

import pytest

from ll4ma_perception.config import PipelineConfig, SamConfig


def test_defaults_match_reference_pipeline():
    cfg = PipelineConfig()
    assert cfg.sam.backend == "sam1" and cfg.sam.color_order == "bgr"
    assert cfg.sam.min_mask_region_area == 300
    seg = cfg.segmentation
    assert (seg.working_width, seg.working_height) == (640, 480)
    assert (seg.depth_min_mm, seg.depth_max_mm) == (250.0, 1500.0)
    assert seg.foreground_overlap == 0.3 and seg.combine_overlap == 0.5 and seg.table_overlap == 0.5


def test_default_sam_points_trade_parity_for_speed():
    # The one deliberate difference from the reference (32): about twice as fast.
    assert PipelineConfig().sam.points_per_side == 16


def test_yaml_round_trip(tmp_path):
    cfg = PipelineConfig(device="cpu", sam=SamConfig(backend="sam2", color_order="rgb"))
    path = tmp_path / "cfg.yaml"
    cfg.to_yaml(path)
    assert PipelineConfig.from_yaml(path) == cfg


def test_partial_dict_keeps_other_defaults():
    cfg = PipelineConfig.from_dict({"stereo": {"valid_iters": 4}})
    assert cfg.stereo.valid_iters == 4
    assert cfg.stereo.max_disp == PipelineConfig().stereo.max_disp


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown"):
        PipelineConfig.from_dict({"sam": {"points_per_sid": 16}})
    with pytest.raises(ValueError, match="unknown"):
        PipelineConfig.from_dict({"devise": "cpu"})


def test_invalid_choices_are_rejected():
    with pytest.raises(ValueError):
        SamConfig(backend="sam3")
    with pytest.raises(ValueError):
        SamConfig(color_order="hsv")


def test_shipped_default_yaml_matches_defaults():
    shipped = files("ll4ma_perception.config") / "default.yaml"
    assert PipelineConfig.from_yaml(shipped) == PipelineConfig()


def test_empty_yaml_gives_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert PipelineConfig.from_yaml(path) == PipelineConfig()
