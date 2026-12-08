from types import SimpleNamespace

import pytest

from ll4ma_perception.cameras import rs_device

# A stand-in for the parts of pyrealsense2 that rs_device uses.
rs = SimpleNamespace(
    stream=SimpleNamespace(color="color", depth="depth", infrared="infrared"),
    option=SimpleNamespace(emitter_enabled="emitter_enabled"),
    camera_info=SimpleNamespace(name="name", serial_number="serial", usb_type_descriptor="usb"),
)


class FakeProfile:
    def __init__(self, stream, index=0):
        self._stream = stream
        self._index = index

    def stream_type(self):
        return self._stream

    def stream_index(self):
        return self._index


class FakeSensor:
    def __init__(self, streams, emitter=True):
        # each stream is a name, or (name, index) for the IR imagers
        self.profiles = [
            FakeProfile(*s) if isinstance(s, tuple) else FakeProfile(s) for s in streams
        ]
        self.emitter = emitter
        self.options = {}

    def get_stream_profiles(self):
        return self.profiles

    def supports(self, option):
        return option == rs.option.emitter_enabled and self.emitter

    def set_option(self, option, value):
        self.options[option] = value


class FakeDevice:
    def __init__(self, name, serial, stereo, usb="3.2"):
        self.info = {"name": name, "serial": serial, "usb": usb}
        self.stereo = stereo

    def get_info(self, key):
        return self.info[key]

    def supports(self, key):
        return key in self.info

    def first_depth_sensor(self):
        return self.stereo


IR_PAIR = [("infrared", 1), ("infrared", 2)]
D435 = FakeDevice("Intel RealSense D435", "111", FakeSensor(["depth", *IR_PAIR]))
D405 = FakeDevice("Intel RealSense D405", "222", FakeSensor(["depth", *IR_PAIR, "color"], False))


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


def test_require_ir_pair_accepts_both_imagers():
    rs_device.require_ir_pair(D435, rs)
    rs_device.require_ir_pair(D405, rs)


def test_require_ir_pair_explains_usb2():
    # over USB 2 the stereo module lists only the left IR stream
    usb2 = FakeDevice("Intel RealSense D415", "333", FakeSensor(["depth", ("infrared", 1)]), "2.1")
    with pytest.raises(RuntimeError, match=r"USB 2\.1.*USB 3 port"):
        rs_device.require_ir_pair(usb2, rs)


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
