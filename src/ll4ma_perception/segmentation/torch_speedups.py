"""fp16 autocast and ``torch.compile`` for SAM's networks (docs/speedups.md, items 2 and 3).

Wrapping happens in place, on ``module.forward``, so the code that calls the module is unchanged.
Outputs are cast back to fp32, so everything downstream sees the same dtypes as before.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from ..config.schema import SamConfig

logger = logging.getLogger(__name__)


def to_float(obj: Any) -> Any:
    """Cast floating-point tensors to fp32, inside tuples, lists and dicts too."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {key: to_float(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_float(value) for value in obj)
    return obj


def autocast(forward: Callable, dtype: Any) -> Callable:
    """``forward`` under CUDA autocast to ``dtype``, with fp32 outputs."""
    import torch

    def run(*args: Any, **kwargs: Any) -> Any:
        with torch.autocast("cuda", dtype=dtype):
            out = forward(*args, **kwargs)
        return to_float(out)

    return run


def speed_up_module(module: Any, dtype: Any | None, compile: bool) -> None:
    """Replace ``module.forward`` with an autocast (``dtype`` not None) and/or compiled version."""
    import torch

    if dtype is None and not compile:
        return
    forward = module.forward
    if dtype is not None:
        forward = autocast(forward, dtype)
    if compile:
        forward = torch.compile(forward)
    module.forward = forward


def speed_up_sam(
    encoder: Any, decoder: Any, cfg: SamConfig, device: str, compile_encoder: bool
) -> None:
    """Apply ``cfg.precision`` and ``cfg.compile`` to SAM's image encoder and prompt decoder.

    Only on CUDA; on other devices the models run unchanged. ``compile_encoder`` is False for
    SAM 2.1, whose small Hiera encoders gained at most 5 ms from compiling.
    """
    import torch

    if not str(device).startswith("cuda"):
        logger.info("SAM speed settings apply on CUDA only; running SAM unchanged on %s", device)
        return
    dtype = torch.float16 if cfg.precision == "fp16" else None
    speed_up_module(encoder, dtype, cfg.compile and compile_encoder)
    speed_up_module(decoder, dtype, cfg.compile)
    if cfg.compile:
        logger.info("SAM will be compiled on the first frame (slow once, then cached on disk)")


def configure_tf32(enabled: bool) -> None:
    """TF32 matrix multiplies (Ampere and newer). False restores PyTorch's default."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = enabled
