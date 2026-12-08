"""QuBER's network inputs, built with torch on the GPU (docs/speedups.md, item 9).

``QuBERPredictor.predict`` builds them in a numpy loop over the masks. This builds the same
tensors, without changing the QuBER fork:

- ``image``: the BGR image and the 3-channel depth, channels first (uint8).
- ``initial_pred_offset``: the masks as QuBER's initial prediction: a heatmap of the mask
  centres (QuBER's Gaussian, pasted with a maximum), then each pixel's offset to the centre of
  its mask, normalised by the image size. Where masks overlap, the last one's offset is kept.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..structures.masks import InstanceMasks
from ..torch_utils import NUMPY_SCALAR_DTYPE, scalar, to_device, torch_dtype


class QuberInputBuilder:
    def __init__(
        self,
        gaussian: np.ndarray,
        sigma: float,
        rgb_on: bool = True,
        depth_on: bool = True,
        device: str = "cpu",
    ) -> None:
        # QuBER pastes its float64 Gaussian into a float32 heatmap with a maximum; taking the
        # maximum with the float32 values instead gives the same heatmap.
        self.gaussian = to_device(np.asarray(gaussian, np.float32), device)
        self.sigma = sigma
        self.rgb_on = rgb_on
        self.depth_on = depth_on
        self.device = device

    @classmethod
    def from_predictor(cls, predictor: Any, device: str) -> QuberInputBuilder:
        """Settings from a ``quber.predictor.QuBERPredictor``."""
        return cls(predictor.g, predictor.sigma, predictor.rgb_on, predictor.depth_on, device)

    def __call__(
        self, bgr: np.ndarray, depth_u8: np.ndarray, masks: InstanceMasks
    ) -> dict[str, Any]:
        """The input dict for QuBER's model, as ``predict`` makes it for the same arguments."""
        height, width = bgr.shape[:2]
        return {
            "height": height,
            "width": width,
            "image": self.image(bgr, depth_u8),
            "initial_pred_offset": self.initial_prediction(masks),
        }

    def image(self, bgr: np.ndarray, depth_u8: np.ndarray) -> Any:
        import torch

        if self.rgb_on and self.depth_on:
            channels = [bgr, depth_u8]
        else:
            channels = [depth_u8 if self.depth_on else bgr]
        return torch.cat([to_device(c, self.device).permute(2, 0, 1) for c in channels])

    def initial_prediction(self, masks: InstanceMasks) -> Any:
        """(3, H, W) float32: centre heatmap, y offsets, x offsets."""
        import torch

        data = to_device(masks.data, self.device)
        height, width = masks.height, masks.width
        heatmap = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        if len(masks) == 0:
            zeros = torch.zeros_like(heatmap)
            return torch.stack([heatmap, zeros, zeros])
        center_y, center_x, nonempty = self._centers(data)
        self._paste_gaussians(heatmap, center_y, center_x, nonempty)
        offset_y, offset_x = self._offsets(data, center_y, center_x)
        return torch.stack([heatmap, offset_y, offset_x])

    def _centers(self, data: Any) -> tuple[Any, Any, Any]:
        """Mean row and column of each mask in float64, as ``np.mean`` of its pixel indices."""
        import torch

        counts = data.flatten(1).sum(1)
        rows = torch.arange(data.shape[1], device=data.device)
        cols = torch.arange(data.shape[2], device=data.device)
        sum_y = (data.sum(2) * rows).sum(1)  # int64: exact
        sum_x = (data.sum(1) * cols).sum(1)
        count = counts.clamp(min=1).double()
        return sum_y.double() / count, sum_x.double() / count, counts > 0

    def _paste_gaussians(self, heatmap: Any, center_y: Any, center_x: Any, nonempty: Any) -> None:
        """QuBER's loop: the Gaussian around each mask's rounded centre, clipped to the image."""
        import torch

        height, width = heatmap.shape
        sigma = self.sigma
        centers = torch.stack([center_y, center_x], 1)[nonempty].tolist()
        for cy, cx in centers:
            y, x = round(cy), round(cx)  # half to even, as numpy
            ul = int(np.round(x - 3 * sigma - 1)), int(np.round(y - 3 * sigma - 1))
            br = int(np.round(x + 3 * sigma + 2)), int(np.round(y + 3 * sigma + 2))
            g_x0, g_x1 = max(0, -ul[0]), min(br[0], width) - ul[0]
            g_y0, g_y1 = max(0, -ul[1]), min(br[1], height) - ul[1]
            h_x0, h_x1 = max(0, ul[0]), min(br[0], width)
            h_y0, h_y1 = max(0, ul[1]), min(br[1], height)
            heatmap[h_y0:h_y1, h_x0:h_x1] = torch.maximum(
                heatmap[h_y0:h_y1, h_x0:h_x1], self.gaussian[g_y0:g_y1, g_x0:g_x1]
            )

    def _offsets(self, data: Any, center_y: Any, center_x: Any) -> tuple[Any, Any]:
        """``(center - coordinate) / size`` for the last mask on each pixel, 0 off the masks.

        Computed in the dtype numpy uses for QuBER's ``float64 - float32_array`` (float32 with
        NumPy 1.x), then stored as float32.
        """
        import torch

        n, height, width = data.shape
        index_dtype = torch.int16 if n < 2**15 else torch.int32
        index = torch.arange(1, n + 1, dtype=index_dtype, device=data.device)[:, None, None]
        last = torch.where(data, index, 0).amax(0).long()  # 1-based, 0: no mask
        covered = last > 0
        mask_of_pixel = (last - 1).clamp(min=0)
        dtype = torch_dtype(NUMPY_SCALAR_DTYPE)
        ys = torch.arange(height, dtype=torch.float32, device=data.device)[:, None]
        xs = torch.arange(width, dtype=torch.float32, device=data.device)[None, :]
        dy = (center_y.to(dtype)[mask_of_pixel] - ys.to(dtype)) / scalar(height, dtype, data.device)
        dx = (center_x.to(dtype)[mask_of_pixel] - xs.to(dtype)) / scalar(width, dtype, data.device)
        zero = torch.zeros((), dtype=torch.float32, device=data.device)
        return torch.where(covered, dy.float(), zero), torch.where(covered, dx.float(), zero)
