"""Intel RealSense D4xx capture: colour, both IR images, and (optionally) the SDK's depth.

Works with cameras that have a separate colour sensor (D435, D455) and with the D405, whose
colour comes from the stereo module (see :mod:`.rs_device`)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..fileio.frame_bundle import FrameBundle
from ..structures.frames import StereoCalibration
from . import rs_device
from .rs_convert import baseline_from_rs, intrinsics_from_rs, transform_from_rs

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RealSenseSettings:
    color_width: int = 640  # 4:3 matches QuBER's 640x480 working size (nothing is stretched)
    color_height: int = 480
    ir_width: int = 848  # the D4xx native IR resolution (D405: forced to the colour size)
    ir_height: int = 480
    fps: int = 30
    emitter: bool = True  # IR dot projector; FFS works with it on or off (D405 has none)
    sensor_depth: bool = True  # also stream the SDK depth (aligned to colour) for comparison
    serial: str | None = None
    warmup_frames: int = 30  # let auto-exposure settle


class RealSenseCamera:
    """Context manager yielding :class:`FrameBundle` captures.

    >>> with RealSenseCamera() as cam:
    ...     bundle = cam.capture()
    ...     result = pipeline.segment_stereo(bundle.to_stereo_frame())
    """

    def __init__(self, settings: RealSenseSettings | None = None) -> None:
        self.settings = settings or RealSenseSettings()
        self._pipeline = None
        self._align = None
        self._depth_scale = 0.001

    def __enter__(self) -> RealSenseCamera:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        import pyrealsense2 as rs

        s = self.settings
        device = rs_device.find_device(rs, s.serial)
        rs_device.require_ir_pair(device, rs)
        (cw, ch), (iw, ih) = rs_device.stream_sizes(
            (s.color_width, s.color_height),
            (s.ir_width, s.ir_height),
            rs_device.color_on_stereo_sensor(device, rs),
        )
        config = rs.config()
        config.enable_device(device.get_info(rs.camera_info.serial_number))
        config.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, s.fps)
        config.enable_stream(rs.stream.infrared, 1, iw, ih, rs.format.y8, s.fps)
        config.enable_stream(rs.stream.infrared, 2, iw, ih, rs.format.y8, s.fps)
        if s.sensor_depth:
            config.enable_stream(rs.stream.depth, iw, ih, rs.format.z16, s.fps)
            self._align = rs.align(rs.stream.color)
        self._pipeline = rs.pipeline()
        profile = self._pipeline.start(config)
        depth_sensor = profile.get_device().first_depth_sensor()
        emitter = rs_device.set_emitter(depth_sensor, rs, s.emitter) and s.emitter
        self._depth_scale = depth_sensor.get_depth_scale()
        self._read_calibration(profile, rs)
        for _ in range(s.warmup_frames):
            self._pipeline.wait_for_frames()
        logger.info(
            "Started %s: colour %dx%d, IR %dx%d, emitter %s",
            rs_device.describe_device(device, rs),
            cw,
            ch,
            iw,
            ih,
            "on" if emitter else "off",
        )

    def _read_calibration(self, profile, rs) -> None:
        color = profile.get_stream(rs.stream.color).as_video_stream_profile()
        ir1 = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2 = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.color_intrinsics = intrinsics_from_rs(color.get_intrinsics())
        self.stereo = StereoCalibration(
            intrinsics_from_rs(ir1.get_intrinsics()), baseline_from_rs(ir1.get_extrinsics_to(ir2))
        )
        self.color_from_left = transform_from_rs(ir1.get_extrinsics_to(color))

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def capture(self) -> FrameBundle:
        if self._pipeline is None:
            raise RuntimeError("camera not started")
        frames = self._pipeline.wait_for_frames()
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        left = np.asanyarray(frames.get_infrared_frame(1).get_data()).copy()
        right = np.asanyarray(frames.get_infrared_frame(2).get_data()).copy()
        depth = None
        if self._align is not None:
            aligned = self._align.process(frames).get_depth_frame()
            depth = np.asanyarray(aligned.get_data()).astype(np.float32) * self._depth_scale
        return FrameBundle(
            color, self.color_intrinsics, left, right, self.stereo, self.color_from_left, depth
        )
