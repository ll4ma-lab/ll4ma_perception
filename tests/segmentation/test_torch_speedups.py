import pytest

torch = pytest.importorskip("torch")

from ll4ma_perception.config import SamConfig  # noqa: E402
from ll4ma_perception.segmentation.torch_speedups import (  # noqa: E402
    configure_tf32,
    speed_up_module,
    speed_up_sam,
    to_float,
)


def test_to_float_casts_nested_floating_tensors_only():
    half = torch.ones(2, dtype=torch.float16)
    ints = torch.ones(2, dtype=torch.int64)
    out = to_float({"a": (half, [ints, half]), "b": "text"})
    assert out["a"][0].dtype == torch.float32 and isinstance(out["a"], tuple)
    assert out["a"][1][0].dtype == torch.int64 and out["a"][1][1].dtype == torch.float32
    assert out["b"] == "text"


def test_nothing_to_do_leaves_forward_alone():
    module = torch.nn.Linear(2, 2)
    speed_up_module(module, None, compile=False)
    assert "forward" not in vars(module)


def test_cpu_device_leaves_sam_unchanged():
    encoder, decoder = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    speed_up_sam(encoder, decoder, SamConfig(), "cpu", compile_encoder=True)
    assert "forward" not in vars(encoder) and "forward" not in vars(decoder)


def test_configure_tf32():
    before = torch.backends.cuda.matmul.allow_tf32
    try:
        configure_tf32(True)
        assert torch.backends.cuda.matmul.allow_tf32
        configure_tf32(False)
        assert not torch.backends.cuda.matmul.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


@pytest.mark.gpu
def test_fp16_autocast_gives_fp32_outputs_close_to_fp32():
    module = torch.nn.Linear(64, 64).cuda()
    x = torch.randn(8, 64, device="cuda")
    expected = module(x)
    speed_up_module(module, torch.float16, compile=False)
    got = module(x)
    assert "forward" in vars(module)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)
