"""ESP32 pod reader, light calibration and manual RED. No hardware needed."""
import json
import time

import pytest

from src import sensor_pod as sp
from src import shift_engine as se


def line(t=27, h=55, ldr=1800, btn=0, wv=0, v=1, dk=None):
    data = {"v": v, "t": t, "h": h, "btn": btn, "wv": wv}
    if ldr is not None:
        data["ldr"] = ldr
    if dk is not None:
        data["dk"] = dk
    return json.dumps(data)


# ---------------------------------------------------------------- parsing
def test_a_good_line_parses():
    assert sp.parse_line(line(t=27, h=55, ldr=1800, btn=2, wv=1)) == {
        "temp_c": 27.0, "rh_pct": 55.0, "ldr": 1800, "btn": 2, "wv": 1, "dark": None}


def test_the_digital_light_flag_parses():
    assert sp.parse_line(line(ldr=None, dk=1))["dark"] is True
    assert sp.parse_line(line(ldr=None, dk=0))["dark"] is False
    assert sp.parse_line(line(ldr=None))["dark"] is None           # not reported
    assert sp.parse_line(line(ldr=None, dk="1"))["dark"] is None   # junk is not a reading
    assert sp.parse_line(line(ldr=None, dk=2))["dark"] is None


@pytest.mark.parametrize("bad", ["", "hello", "{", "[1,2]", "null", line(v=2),
                                 '{"t":27}', "\x00\xff"])
def test_garbage_is_ignored(bad):
    assert sp.parse_line(bad) is None


def test_failed_dht_reads_and_absurd_values_become_none_not_alerts():
    p = sp.parse_line('{"v":1,"t":null,"h":250,"ldr":99999,"btn":0,"wv":0}')
    assert p["temp_c"] is None and p["rh_pct"] is None and p["ldr"] is None
    assert sp.parse_line('{"v":1,"t":true,"h":50,"ldr":10}')["temp_c"] is None
    assert sp.parse_line('{"v":1,"t":-300,"h":50,"ldr":10}')["temp_c"] is None


# ---------------------------------------------------------------- light calibration
def test_calibration_works_whichever_way_the_board_reads():
    brighter_is_higher = sp.LightCalibration(dark_raw=100, bright_raw=2100, bright_lux=500)
    brighter_is_lower = sp.LightCalibration(dark_raw=3900, bright_raw=1900, bright_lux=500)
    for cal in (brighter_is_higher, brighter_is_lower):
        assert cal.to_lux(cal.dark_raw) == 0
        assert cal.to_lux(cal.bright_raw) == pytest.approx(500)
    assert brighter_is_higher.to_lux(1100) == pytest.approx(250)
    assert brighter_is_lower.to_lux(2900) == pytest.approx(250)


def test_calibration_never_goes_negative_or_runs_away():
    cal = sp.LightCalibration(2000, 2100, 500)         # marks close together: steep scale
    assert cal.to_lux(0) == 0
    assert cal.to_lux(4095) == pytest.approx(2000)    # capped at 4x the bright mark


def test_calibration_with_marks_too_close_is_unusable():
    cal = sp.LightCalibration(1000, 1040, 500)
    assert not cal.usable and cal.to_lux(1020) is None
    assert sp.LightCalibration(1000, 2000, 0).to_lux(1500) is None


def test_calibration_saves_and_loads_and_survives_a_bad_file(tmp_path):
    path = tmp_path / "pod_light.json"
    sp.LightCalibration(120, 2400, 450).save(path)
    assert sp.LightCalibration.load(path) == sp.LightCalibration(120, 2400, 450)
    path.write_text("not json")
    assert sp.LightCalibration.load(path) is None
    assert sp.LightCalibration.load(tmp_path / "missing.json") is None


# ---------------------------------------------------------------- the pod over a fake port
class FakePort:
    def __init__(self, lines=()):
        self.lines, self.closed, self.fail = list(lines), False, False

    def feed(self, *lines):
        self.lines += [l if isinstance(l, bytes) else l.encode() + b"\n" for l in lines]

    def readline(self):
        if self.fail:
            raise OSError("device disconnected")
        if self.lines:
            return self.lines.pop(0)
        time.sleep(0.005)
        return b""

    def close(self):
        self.closed = True


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def pod():
    port, clock = FakePort(), Clock()
    p = sp.SensorPod("FAKE", opener=lambda *a, **k: port, clock=clock)
    p.port_obj, p.clock = port, clock
    yield p
    p.close()


def test_nothing_is_reported_before_the_pod_speaks(pod):
    assert pod.reading() is None and not pod.connected()


def test_digital_light_reaches_the_reading(pod):
    pod.port_obj.feed(line(ldr=None, dk=1))
    assert wait_for(lambda: pod.reading() is not None)
    r = pod.reading()
    assert r.dark is True and r.light_raw is None
    pod.port_obj.feed(line(ldr=None, dk=0))
    assert wait_for(lambda: pod.reading().dark is False)           # False is a reading, not "missing"


def test_readings_flow_through(pod):
    pod.port_obj.feed(line(t=31, h=48, ldr=900))
    assert wait_for(lambda: pod.reading() is not None)
    r = pod.reading()
    assert (r.temp_c, r.rh_pct, r.light_raw) == (31.0, 48.0, 900) and pod.connected()


def test_a_press_counts_once_and_old_counts_are_not_replayed(pod):
    pod.port_obj.feed(line(btn=7))                         # pod has been running a while
    assert wait_for(lambda: pod.reading() is not None)
    assert pod.take_presses() == 0                         # not a new press
    pod.port_obj.feed(line(btn=8))
    assert wait_for(lambda: pod.take_presses.__self__._presses == 1)
    assert pod.take_presses() == 1 and pod.take_presses() == 0


def test_two_presses_between_lines_are_both_counted(pod):
    pod.port_obj.feed(line(btn=0), line(btn=2))
    assert wait_for(lambda: pod._presses == 2)


def test_a_pod_restart_is_not_a_press(pod):
    pod.port_obj.feed(line(btn=5), line(btn=0), line(btn=1))
    assert wait_for(lambda: pod._counts == (1, 0))
    assert pod.take_presses() == 1                         # only the real press after reboot


def test_waves_count_only_when_asked(pod):
    pod.port_obj.feed(line(wv=0), line(wv=1))
    assert wait_for(lambda: pod._waves == 1)
    assert pod.take_presses(include_waves=False) == 0
    pod.port_obj.feed(line(wv=2))
    assert wait_for(lambda: pod._waves == 1)
    assert pod.take_presses(include_waves=True) == 1


def test_a_missed_dht_read_keeps_the_last_good_value_briefly(pod):
    pod.port_obj.feed(line(t=30))
    assert wait_for(lambda: pod.reading() is not None)
    pod.port_obj.feed('{"v":1,"t":null,"h":null,"ldr":900,"btn":0,"wv":0}')
    assert wait_for(lambda: pod._good["ldr"][0] == 900)
    assert pod.reading().temp_c == 30.0                    # held
    pod.clock.now += sp.HOLD_LAST_GOOD_S + 1
    pod.port_obj.feed('{"v":1,"t":null,"h":null,"ldr":901,"btn":0,"wv":0}')
    assert wait_for(lambda: pod._good["ldr"][0] == 901)
    assert pod.reading().temp_c is None                    # too old: now unknown


def test_silence_means_disconnected(pod):
    pod.port_obj.feed(line())
    assert wait_for(pod.connected)
    pod.clock.now += sp.STALE_S + 1
    assert not pod.connected()


def test_garbage_between_good_lines_does_not_break_it(pod):
    pod.port_obj.feed(b"\xff\xfe boot noise\n", "ets Jun  8 2016", line(t=22))
    assert wait_for(lambda: pod.reading() is not None) and pod.reading().temp_c == 22.0


def test_unplugging_the_cable_is_reported_and_the_port_is_released(pod):
    pod.port_obj.feed(line())
    assert wait_for(pod.connected)
    pod.port_obj.fail = True
    assert wait_for(lambda: pod.error is not None)
    assert "lost" in pod.error and not pod.connected()
    assert wait_for(lambda: pod.port_obj.closed)


# ---------------------------------------------------------------- manual RED
def test_digital_light_board_drives_the_tower():
    tower = se.LedTower()
    dark = tower.update(0, 0, se.SensorReading(lux=None, too_dark=True))
    assert dark.state == "AMBER" and any("too dark" in r for r in dark.reasons)
    assert not any("unavailable" in r for r in dark.reasons)
    bright = tower.update(1, 0, se.SensorReading(lux=None, too_dark=False))
    assert bright.state == "GREEN"
    # No light information at all is still reported as unavailable.
    assert "Sensor reading unavailable" in tower.update(2, 0, se.SensorReading(lux=None)).reasons


def test_manual_red_turns_the_tower_red_and_clears():
    tower = se.LedTower()
    status = tower.update(0, 0, se.SensorReading(manual_red=True))
    assert status.state == "RED" and "manually" in status.reasons[0]
    assert "safety_officer" in status.notify
    assert tower.update(1, 0, se.SensorReading()).state == "GREEN"
