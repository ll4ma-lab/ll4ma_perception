"""Helpers for the torch versions of the numpy stages (docs/speedups.md, items 7–13).

Those stages give exactly the numpy results. Two rules make that hold on CUDA:

- Divide by a tensor on the device, from :func:`scalar`, never by a Python number. On CUDA,
  PyTorch divides by a Python number by multiplying with its reciprocal. For float32 that
  differs from numpy's division in the last bit for most values.
- Do arithmetic in the dtype numpy uses for the same expression. NumPy 1.x computes
  ``float32_array - float64_scalar`` in float32 (see :data:`NUMPY_SCALAR_DTYPE`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The dtype of ``float64 scalar - float32 array`` in this numpy: float32 in NumPy 1.x, float64
# from NumPy 2 on.
NUMPY_SCALAR_DTYPE = (np.float64(1.0) - np.zeros(1, np.float32)).dtype


def to_device(array: np.ndarray, device: Any) -> Any:
    """``array`` as a tensor on ``device``, made C-contiguous first if needed."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


def scalar(value: float, dtype: Any, device: Any) -> Any:
    """A 0-d tensor on ``device``, to divide by (see the module docstring)."""
    import torch

    return torch.tensor(value, dtype=dtype, device=device)


def torch_dtype(dtype: np.dtype) -> Any:
    import torch

    return {np.dtype(np.float32): torch.float32, np.dtype(np.float64): torch.float64}[dtype]
