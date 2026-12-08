"""Shared by the integration tests: the RealSense sample capture, if one is present."""

from __future__ import annotations

from pathlib import Path

import pytest

from ll4ma_perception.fileio.frame_bundle import FrameBundle

SAMPLE_BUNDLE = Path(__file__).parents[1] / "data" / "sample_bundle"


def find_sample_bundle(root: Path) -> Path | None:
    """``root`` itself if it is a bundle, else the first ``root/*/bundle`` (``--save`` layout)."""
    if (root / "calibration.yaml").exists():
        return root
    found = sorted(p.parent for p in root.glob("*/bundle/calibration.yaml"))
    return found[0] if found else None


@pytest.fixture(scope="session")
def sample_bundle() -> FrameBundle:
    """``tests/data/sample_bundle``, made with ``realsense-demo --save ... --frames 1``."""
    path = find_sample_bundle(SAMPLE_BUNDLE)
    if path is None:
        pytest.skip("no tests/data/sample_bundle (realsense-demo --save tests/data/sample_bundle)")
    return FrameBundle.load(path)
