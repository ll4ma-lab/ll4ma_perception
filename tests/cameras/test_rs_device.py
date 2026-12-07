from types import SimpleNamespace

import pytest

from ll4ma_perception.cameras import rs_device

# A stand-in for the parts of pyrealsense2 that rs_device uses.
rs = SimpleNamespace(
    stream=SimpleNamespace(color="color", depth="depth", infrared="infrared"),
    option=SimpleNamespace(emitter_enabled="emitter_enabled"),
    camera_info=SimpleNamespace(name="name", serial_number="serial"),
)


class FakeProfile:
    def __init__(self, stream):
        self._stream = stream

    def stream_type(self):
        return self._stream


class FakeSensor:
    def __init__(self, streams, emitter=True):
        self.profiles = [FakeProfile(s) for s in streams]
        self.emitter = emitter
        self.options = {}

    def get_stream_profiles(self):
        return self.profiles

    def supports(self, option):
        return option == rs.option.emitter_enabled and self.emitter

    def set_option(self, option, value):
        self.options[option] = value


class FakeDevice:
    def __init__(self, name, serial, stereo):
        self.info = {"name": name, "serial": serial}
        self.stereo = stereo

    def get_info(self, key):
        return self.info[key]

    def first_depth_sensor(self):
        return self.stereo


D435 = FakeDevice("Intel RealSense D435", "111", FakeSensor(["depth", "infrared"]))
D405 = FakeDevice("Intel RealSense D405", "222", FakeSensor(["depth", "infrared", "color"], False))


def with_devices(*devices):
    context = SimpleNamespace(query_devices=lambda: list(devices))
    return SimpleNamespace(**vars(rs), context=lambda: context)


def test_find_device_first_or_by_serial():
    fake_rs = with_devices(D435, D405)
    assert rs_device.find_device(fake_rs) is D435
    assert rs_device.find_device(fake_rs, "222") is D405


@pytest.mark.parametrize("serial", [None, "999"])
def test_find_device_explains_when_missing(serial):
    devices = [D435] if serial else []
    with pytest.raises(RuntimeError, match="No RealSense camera"):
        rs_device.find_device(with_devices(*devices), serial)


def test_describe_device():
    assert rs_device.describe_device(D405, rs) == "Intel RealSense D405 (222)"


def test_color_on_stereo_sensor():
    assert rs_device.color_on_stereo_sensor(D405, rs)
    assert not rs_device.color_on_stereo_sensor(D435, rs)


def test_stream_sizes_separate_sensors_keep_both():
    assert rs_device.stream_sizes((640, 480), (848, 480), False) == ((640, 480), (848, 480))


def test_stream_sizes_shared_sensor_uses_colour_size():
    assert rs_device.stream_sizes((640, 480), (848, 480), True) == ((640, 480), (640, 480))


@pytest.mark.parametrize("on", [True, False])
def test_set_emitter_when_supported(on):
    sensor = FakeSensor([], emitter=True)
    assert rs_device.set_emitter(sensor, rs, on)
    assert sensor.options == {"emitter_enabled": 1.0 if on else 0.0}


def test_set_emitter_without_projector_does_nothing():
    sensor = FakeSensor([], emitter=False)
    assert not rs_device.set_emitter(sensor, rs, True)
    assert sensor.options == {}
