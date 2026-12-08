"""SAM's proposals in a background thread on their own CUDA stream (docs/speedups.md, item 10).

SAM's proposals need only the colour image, so they can run while the main thread estimates
stereo depth and runs preprocessing and LMFFNet. The work is the same, only overlapped, so the
masks are the same.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from ..structures.masks import InstanceMasks


class BackgroundProposer:
    """Runs ``propose(rgb)`` in a worker thread, on a second CUDA stream of ``device``.

    The first frame of each kind (``key``, e.g. the frame type and image sizes) is not
    overlapped. That frame compiles the models, and ``torch.compile`` cannot trace a model in
    one thread while another thread runs compiled code: PyTorch's "FX tracing" flag is global,
    so the compiled code in the other thread raises an error.
    """

    def __init__(self, propose: Callable[[np.ndarray], InstanceMasks], device: str) -> None:
        import torch

        self._propose = propose
        self._stream = torch.cuda.Stream(device=device)
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="sam-proposals")
        self._warm: set[Hashable] = set()

    def start(self, rgb: np.ndarray, key: Hashable) -> Future[InstanceMasks] | None:
        """Proposals for ``rgb``, running; ``None`` for the first frame of kind ``key``."""
        if key not in self._warm:
            return None
        return self._worker.submit(self._run, rgb)

    def frame_done(self, key: Hashable) -> None:
        """A frame of kind ``key`` has completed: later ones can be overlapped."""
        self._warm.add(key)

    def _run(self, rgb: np.ndarray) -> InstanceMasks:
        import torch

        with torch.cuda.stream(self._stream):
            masks = self._propose(rgb)
        self._stream.synchronize()
        return masks
