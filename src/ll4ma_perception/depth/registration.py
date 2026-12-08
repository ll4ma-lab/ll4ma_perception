"""Reproject a depth image into another camera (e.g. RealSense IR1 -> colour camera)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..structures.camera import CameraIntrinsics, RigidTransform
from ..torch_utils import scalar, to_device


class DepthRegistrar:
    """Forward-warps depth with a z-buffer (the nearest surface wins at each target pixel).

    Forward warping leaves small gaps where the target samples more densely than the source;
    zero pixels with a valid neighbour within ``hole_fill_px`` take the nearest (smallest)
    neighbouring depth.

    Runs with torch on ``device``, with the same arithmetic as the numpy version this replaced
    (``tests/reference_impls.py``): float32 back-projection, a float32 rigid transform and a
    float64 projection, so the result is the same to the bit.
    """

    def __init__(self, hole_fill_px: int = 1, device: str = "cpu") -> None:
        self.hole_fill_px = hole_fill_px
        self.device = device

    def __call__(
        self,
        depth: np.ndarray,
        source: CameraIntrinsics,
        target: CameraIntrinsics,
        target_from_source: RigidTransform,
    ) -> np.ndarray:
        import torch

        depth_t = to_device(depth, self.device)
        v, u = torch.nonzero(torch.isfinite(depth_t) & (depth_t > 0), as_tuple=True)
        points = self._backproject(u, v, depth_t[v, u].float(), source)
        points = self._transform(points, target_from_source)
        points = points[points[:, 2] > 0]
        u_t, v_t = self._project(points, target)
        inside = (u_t >= 0) & (u_t < target.width) & (v_t >= 0) & (v_t < target.height)
        registered = torch.full(
            (target.height * target.width,), torch.inf, dtype=torch.float32, device=self.device
        )
        flat = v_t[inside] * target.width + u_t[inside]
        registered.scatter_reduce_(0, flat, points[inside, 2], reduce="amin")  # exact: a minimum
        registered = registered.reshape(target.height, target.width)
        registered[torch.isinf(registered)] = 0
        return self._fill_holes(registered).cpu().numpy()

    def fill_holes(self, depth: np.ndarray) -> np.ndarray:
        """Zero pixels take the smallest depth within ``hole_fill_px``, if there is one."""
        if self.hole_fill_px <= 0:
            return depth
        return self._fill_holes(to_device(np.asarray(depth, np.float32), self.device)).cpu().numpy()

    def _fill_holes(self, depth: Any) -> Any:
        import torch
        from torch.nn.functional import max_pool2d

        if self.hole_fill_px <= 0:
            return depth
        r = self.hole_fill_px
        with_inf = torch.where(depth > 0, depth, torch.inf)
        # A minimum filter; max_pool2d's padding never wins, like OpenCV's border of inf.
        nearest = -max_pool2d(-with_inf[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
        return torch.where((depth == 0) & torch.isfinite(nearest), nearest, depth)

    @staticmethod
    def _backproject(u: Any, v: Any, z: Any, camera: CameraIntrinsics) -> Any:
        """``geometry.projection.backproject_pixels`` in torch (float32)."""
        import torch

        fx = scalar(camera.fx, torch.float32, z.device)
        fy = scalar(camera.fy, torch.float32, z.device)
        x = (u.float() - camera.cx) / fx * z
        y = (v.float() - camera.cy) / fy * z
        return torch.stack([x, y, z], 1)

    @staticmethod
    def _transform(points: Any, transform: RigidTransform) -> Any:
        """``RigidTransform.apply`` for float32 points.

        numpy computes ``points @ R.T`` with BLAS: per output, float32 fused multiply-adds
        over x, y, z in order. A product of two float32 values is exact in float64, so
        rounding each step to float32 reproduces that, here or on the GPU, whatever the TF32
        setting.
        """
        import torch

        rotation = torch.tensor(transform.rotation.astype(np.float32), device=points.device)
        translation = torch.tensor(transform.translation.astype(np.float32), device=points.device)
        xyz = points.double()
        rows = []
        for i in range(3):
            acc = (xyz[:, 0] * rotation[i, 0].double()).float()
            acc = (xyz[:, 1] * rotation[i, 1].double() + acc.double()).float()
            acc = (xyz[:, 2] * rotation[i, 2].double() + acc.double()).float()
            rows.append(acc + translation[i])
        return torch.stack(rows, 1)

    @staticmethod
    def _project(points: Any, camera: CameraIntrinsics) -> tuple[Any, Any]:
        """Rounded pixel coordinates, as ``geometry.projection.project_points`` (float64)."""
        import torch

        xyz = points.double()
        u = camera.fx * xyz[:, 0] / xyz[:, 2] + camera.cx
        v = camera.fy * xyz[:, 1] / xyz[:, 2] + camera.cy
        return torch.round(u).long(), torch.round(v).long()
