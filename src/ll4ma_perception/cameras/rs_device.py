"""Per-model differences between RealSense D4xx cameras, decided from what the device reports.

* D435/D455: colour comes from a separate RGB sensor, so colour and IR can use different
  resolutions, and there is an IR dot projector.
* D405: colour comes from the stereo module itself (its imagers are colour sensors), so every
  stream must share one resolution, and there is no projector.

``rs`` is the ``pyrealsense2`` module, passed in so this file imports without the SDK.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

Size = tuple[int, int]


def find_device(rs, serial: str | None = None):
    """The first connected camera, or the one with ``serial``."""
    devices = list(rs.context().query_devices())
    if serial:
        devices = [d for d in devices if d.get_info(rs.camera_info.serial_number) == serial]
    if not devices:
        which = f"with serial {serial} " if serial else ""
        raise RuntimeError(f"No RealSense camera {which}found (check the USB 3 cable)")
    return devices[0]


def describe_device(device, rs) -> str:
    """E.g. ``"Intel RealSense D405 (130322271555)"``."""
    name = device.get_info(rs.camera_info.name)
    return f"{name} ({device.get_info(rs.camera_info.serial_number)})"


def require_ir_pair(device, rs) -> None:
    """Raise a clear error if the camera cannot stream the right IR image (index 2).

    Over USB 2 a D4xx offers only the left IR image, and the SDK then fails with nothing
    more than "Couldn't resolve requests"."""
    stereo = device.first_depth_sensor()
    if any(
        p.stream_type() == rs.stream.infrared and p.stream_index() == 2
        for p in stereo.get_stream_profiles()
    ):
        return
    usb_info = rs.camera_info.usb_type_descriptor
    usb = device.get_info(usb_info) if device.supports(usb_info) else "unknown"
    raise RuntimeError(
        f"{describe_device(device, rs)} offers no right IR stream (connected as USB {usb}). "
        "Over USB 2 it streams only the left IR image: plug it into a USB 3 port with a "
        "USB 3 cable, and if the camera end is USB-C, try flipping that plug."
    )


def color_on_stereo_sensor(device, rs) -> bool:
    """True if the stereo module also streams colour (D405)."""
    stereo = device.first_depth_sensor()
    return any(p.stream_type() == rs.stream.color for p in stereo.get_stream_profiles())


def stream_sizes(color: Size, ir: Size, shared_sensor: bool) -> tuple[Size, Size]:
    """(colour size, IR size) to request. One sensor streams at one resolution, so a camera
    whose colour comes from the stereo module gets the colour size for IR as well."""
    if shared_sensor and ir != color:
        logger.info("Colour and IR share a sensor on this camera: IR at %dx%d", *color)
        return color, color
    return color, ir


def set_emitter(depth_sensor, rs, on: bool) -> bool:
    """Switch the IR projector; returns False (and changes nothing) if there is none."""
    if not depth_sensor.supports(rs.option.emitter_enabled):
        if on:
            logger.info("This camera has no IR projector; ignoring emitter=on")
        return False
    depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if on else 0.0)
    return True
