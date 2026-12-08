import numpy as np
import pytest

from ll4ma_perception.segmentation.lmffnet import (
    FOREGROUND_CLASS,
    LmffnetForeground,
    build_lmffnet_input,
)

torch = pytest.importorskip("torch")


def test_input_shape_and_normalization():
    rgb = np.zeros((4, 5, 3), np.uint8)
    rgb[..., 0] = 255  # red -> last channel after BGR conversion
    depth = np.full((4, 5, 3), 255, np.uint8)
    x = build_lmffnet_input(rgb, depth)
    assert x.shape == (1, 6, 4, 5) and x.dtype == np.float32
    # channel 2 is red (BGR order) standardized with the *third* ImageNet statistics
    np.testing.assert_allclose(x[0, 2], (1.0 - 0.406) / 0.225, rtol=1e-6)
    np.testing.assert_allclose(x[0, 0], (0.0 - 0.485) / 0.229, rtol=1e-6)
    np.testing.assert_allclose(x[0, 3:], 1.0)


def test_parity_with_quber_standardization():
    quber_utils = pytest.importorskip("quber.preprocess_utils")
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (6, 7, 3)).astype(np.uint8)
    depth = rng.integers(0, 256, (6, 7, 3)).astype(np.uint8)
    expected_color = quber_utils.standardize_image(rgb[:, :, ::-1])
    x = build_lmffnet_input(rgb, depth)
    np.testing.assert_array_equal(x[0, :3], expected_color.transpose(2, 0, 1))


def test_segment_returns_foreground_class():
    def network(x):
        logits = torch.zeros(1, 3, *x.shape[2:])
        logits[0, FOREGROUND_CLASS, :2] = 1.0  # top two rows are objects
        return logits

    fg = LmffnetForeground(network).segment(
        np.zeros((4, 5, 3), np.uint8), np.zeros((4, 5, 3), np.uint8)
    )
    assert fg.dtype == bool and fg.shape == (4, 5)
    assert fg[:2].all() and not fg[2:].any()


@pytest.mark.parametrize("seed", range(3))
def test_tensor_input_equals_numpy_definition(seed, device):
    from ll4ma_perception.segmentation.lmffnet import lmffnet_input_tensor

    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, (48, 64, 3)).astype(np.uint8)
    depth = rng.integers(0, 256, (48, 64, 1)).astype(np.uint8).repeat(3, axis=2)
    # every uint8 value, so each of the 256 divisions is checked
    rgb[0, :64, 0] = depth[1, :64, 0] = np.arange(64)
    rgb[2:6, :, :] = np.arange(256, dtype=np.uint8).reshape(4, 64, 1)
    got = lmffnet_input_tensor(rgb, depth, device)
    assert got.dtype == torch.float32 and got.is_contiguous()
    np.testing.assert_array_equal(got.cpu().numpy(), build_lmffnet_input(rgb, depth))
