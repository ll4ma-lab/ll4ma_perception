import numpy as np
import pytest

from ll4ma_perception.cli.main import build_parser, main
from ll4ma_perception.config import PipelineConfig
from ll4ma_perception.fileio.calibration import save_intrinsics
from ll4ma_perception.fileio.images import save_depth, save_rgb
from ll4ma_perception.structures import PerceptionResult, SegmentedPointCloud


def test_parser_has_all_commands():
    parser = build_parser()
    for argv in (
        ["segment", "--bundle", "x"],
        ["weights", "list"],
        ["realsense-demo"],
        ["config", "c.yaml"],
    ):
        assert parser.parse_args(argv).handler


def test_config_command_writes_defaults(tmp_path):
    assert main(["config", str(tmp_path / "c.yaml")]) == 0
    assert PipelineConfig.from_yaml(tmp_path / "c.yaml") == PipelineConfig()


def test_weights_list_and_hash(tmp_path, capsys):
    assert main(["weights", "list"]) == 0
    assert "quber" in capsys.readouterr().out
    (tmp_path / "f").write_bytes(b"abc")
    main(["weights", "hash", str(tmp_path / "f")])
    assert capsys.readouterr().out.startswith("ba7816bf")


def test_segment_needs_inputs():
    with pytest.raises(SystemExit):
        main(["segment", "--rgb", "a.png"])


def test_segment_files(tmp_path, monkeypatch, scene, intrinsics):
    rgb, depth, masks = scene
    save_rgb(tmp_path / "rgb.png", rgb)
    save_depth(tmp_path / "depth.png", depth)
    save_intrinsics(tmp_path / "k.yaml", intrinsics)
    seen = {}

    class FakePipeline:
        def segment_rgbd(self, rgb_in, depth_in, intrinsics_in, table):
            seen["shape"] = rgb_in.shape
            np.testing.assert_allclose(depth_in, depth, atol=1e-3)
            return PerceptionResult(
                rgb_in, depth_in, intrinsics_in, masks, SegmentedPointCloud.empty()
            )

    monkeypatch.setattr(
        "ll4ma_perception.pipeline.PerceptionPipeline.from_config", lambda cfg: FakePipeline()
    )
    out = tmp_path / "out"
    argv = [
        "segment",
        "--rgb",
        str(tmp_path / "rgb.png"),
        "--depth",
        str(tmp_path / "depth.png"),
        "--intrinsics",
        str(tmp_path / "k.yaml"),
        "--out",
        str(out),
    ]
    assert main(argv) == 0
    assert seen["shape"] == (480, 640, 3) and (out / "labels.png").exists()
