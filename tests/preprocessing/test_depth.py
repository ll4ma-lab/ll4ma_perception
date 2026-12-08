import numpy as np
import pytest

from ll4ma_perception.preprocessing import DepthInpainter, DepthNormalizer


class TestDepthNormalizer:
    def test_range_end_points(self):
        out = DepthNormalizer()(np.array([[0.0, 0.25, 0.875, 1.5, 3.0]], np.float32))
        assert out.shape == (1, 5, 3) and out.dtype == np.uint8
        np.testing.assert_array_equal(out[0, :, 0], [0, 0, 127, 255, 255])

    def test_channels_are_identical(self):
        out = DepthNormalizer()(np.random.default_rng(0).uniform(0, 2, (4, 4)))
        assert (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()

    def test_float32_metres_floor_like_integer_millimetres(self):
        # 1.234 m is 1233.99997 mm in float32; the reference sees 1234 mm.
        mm = np.arange(250, 1501, dtype=np.uint16)
        expected = np.uint8((mm.astype(np.float64) - 250) / 1250 * 255)
        out = DepthNormalizer()((mm / 1000.0).astype(np.float32)[None])
        np.testing.assert_array_equal(out[0, :, 0], expected)

    def test_does_not_modify_input(self):
        depth = np.array([[0.1, 2.0]], np.float32)
        original = depth.copy()
        DepthNormalizer()(depth)
        np.testing.assert_array_equal(depth, original)

    def test_custom_range_and_validation(self):
        assert DepthNormalizer(500, 1000)(np.array([[0.75]]))[0, 0, 0] == 127
        with pytest.raises(ValueError):
            DepthNormalizer(1000, 500)

    def test_parity_with_quber(self):
        quber_utils = pytest.importorskip("quber.preprocess_utils")
        rng = np.random.default_rng(0)
        mm = rng.integers(0, 2500, size=(48, 64)).astype(np.uint16)
        expected = quber_utils.normalize_depth(mm.copy())
        np.testing.assert_array_equal(DepthNormalizer()(mm / 1000.0), expected)


class TestDepthInpainter:
    def test_fills_zeros_and_keeps_valid_pixels(self):
        depth = np.full((20, 20, 3), 100, np.uint8)
        depth[8:12, 8:12] = 0
        out = DepthInpainter()(depth)
        assert (out[8:12, 8:12] > 0).all()
        valid = np.ones((20, 20), bool)
        valid[8:12, 8:12] = False
        assert (out[valid] == 100).all()

    def test_parity_with_quber(self):
        quber_utils = pytest.importorskip("quber.preprocess_utils")
        rng = np.random.default_rng(1)
        depth = rng.integers(0, 255, size=(48, 64, 1)).astype(np.uint8).repeat(3, axis=2)
        depth[rng.random((48, 64)) < 0.1] = 0
        np.testing.assert_array_equal(
            DepthInpainter()(depth), quber_utils.inpaint_depth(depth.copy())
        )


class TestDepthInpainterOneChannel:
    """Inpainting one of three identical channels gives the three-channel result."""

    @pytest.mark.parametrize("seed", range(4))
    def test_matches_inpainting_all_channels(self, seed):
        import reference_impls as ref

        rng = np.random.default_rng(seed)
        depth = DepthNormalizer()(rng.uniform(0.0, 1.6, (60, 80)).astype(np.float32))
        depth[rng.random((60, 80)) < 0.15] = 0
        depth[20:30, 30:45] = 0  # a large hole
        np.testing.assert_array_equal(DepthInpainter()(depth), ref.inpaint_depth(depth))

    def test_different_channels_use_the_full_path(self):
        import reference_impls as ref

        rng = np.random.default_rng(9)
        depth = rng.integers(0, 255, (30, 40, 3)).astype(np.uint8)
        depth[rng.random((30, 40)) < 0.1] = 0
        np.testing.assert_array_equal(DepthInpainter()(depth), ref.inpaint_depth(depth))
