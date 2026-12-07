import numpy as np
import pytest

from ll4ma_perception.fileio import images


def test_rgb_round_trip(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (6, 8, 3)).astype(np.uint8)
    images.save_rgb(tmp_path / "a.png", rgb)
    np.testing.assert_array_equal(images.load_rgb(tmp_path / "a.png"), rgb)


def test_depth_png_is_millimetres(tmp_path):
    depth = np.array([[0.0, 0.5, 1.234]], np.float32)
    images.save_depth(tmp_path / "d.png", depth)
    raw = images.load_labels(tmp_path / "d.png")  # raw 16-bit read
    np.testing.assert_array_equal(raw, [[0, 500, 1234]])
    np.testing.assert_allclose(images.load_depth(tmp_path / "d.png"), [[0, 0.5, 1.234]], atol=1e-6)


def test_depth_npy_metres_or_millimetres(tmp_path):
    np.save(tmp_path / "m.npy", np.array([[0.5, np.nan]], np.float32))
    np.testing.assert_allclose(images.load_depth(tmp_path / "m.npy"), [[0.5, 0.0]])
    np.save(tmp_path / "mm.npy", np.array([[500]], np.uint16))
    np.testing.assert_allclose(images.load_depth(tmp_path / "mm.npy"), [[0.5]])


def test_depth_png_must_be_16_bit(tmp_path):
    images.save_gray(tmp_path / "g.png", np.zeros((2, 2), np.uint8))
    with pytest.raises(ValueError):
        images.load_depth(tmp_path / "g.png")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        images.load_rgb(tmp_path / "missing.png")


def test_labels_round_trip(tmp_path):
    labels = np.array([[0, 1], [300, 2]], np.uint16)
    images.save_labels(tmp_path / "l.png", labels)
    np.testing.assert_array_equal(images.load_labels(tmp_path / "l.png"), labels)
