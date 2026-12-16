"""ESP32 sensor pod, read over USB serial.

The pod prints one JSON line about once a second:

    {"v":1,"t":27,"h":55,"dk":0,"btn":3,"wv":0}

    t, h   DHT11 temperature (deg C) and relative humidity (%), null if a read failed
    dk     1 if the digital LDR board says "too dark", 0 if bright enough
    ldr    optional raw analog LDR reading, 0..4095 (see LightCalibration)
    btn    how many times the Discomfort button has been pressed since power-up
    wv     how many hand waves the IR obstacle sensor has counted since power-up

Counters, not flags, so a press is never missed between two lines. Nothing here
controls any machine: the pod only reports.
"""
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

BAUD = 115200
STALE_S = 5.0            # no line for this long: the pod counts as disconnected
HOLD_LAST_GOOD_S = 15.0  # a DHT11 misses a read now and then; keep the last good one briefly
CAL_PATH = Path(__file__).resolve().parents[1] / "data" / "cache" / "pod_light.json"
MIN_CAL_SPAN = 100       # ADC counts between the dark and bright marks, or it is unusable


def _number(value, low, high):
    """A finite number inside [low, high], else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not low <= value <= high:
        return None
    return float(value)


def parse_line(line):
    """One serial line -> dict, or None if it is not a valid pod line."""
    try:
        data = json.loads(line)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("v") != 1:
        return None
    ldr = _number(data.get("ldr"), 0, 4095)
    dk = data.get("dk")
    return {
        "dark": bool(dk) if dk in (0, 1) and not isinstance(dk, str) else None,
        "temp_c": _number(data.get("t"), -40, 80),
        "rh_pct": _number(data.get("h"), 0, 100),
        "ldr": None if ldr is None else int(ldr),
        "btn": int(_number(data.get("btn"), 0, 2**32) or 0),
        "wv": int(_number(data.get("wv"), 0, 2**32) or 0),
    }


@dataclass
class LightCalibration:
    """Turns the LDR's raw number into approximate lux.

    The LDR module has no fixed scale, and which way it reads (bright = high or
    bright = low) depends on the board. Two marks fix both: the raw value in the
    dark, and the raw value in a spot whose lux you know (a phone light-meter app).
    """
    dark_raw: int
    bright_raw: int
    bright_lux: float

    @property
    def usable(self):
        return abs(self.bright_raw - self.dark_raw) >= MIN_CAL_SPAN and self.bright_lux > 0

    def to_lux(self, raw):
        if raw is None or not self.usable:
            return None
        fraction = (raw - self.dark_raw) / (self.bright_raw - self.dark_raw)
        return max(0.0, min(fraction, 4.0)) * self.bright_lux

    def save(self, path=CAL_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__), encoding="utf-8")

    @classmethod
    def load(cls, path=CAL_PATH):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            cal = cls(int(data["dark_raw"]), int(data["bright_raw"]), float(data["bright_lux"]))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return cal if cal.usable else None


@dataclass
class PodReading:
    temp_c: float        # None if there has been no good reading for HOLD_LAST_GOOD_S
    rh_pct: float
    light_raw: int       # None for a digital-only LDR board
    age_s: float         # seconds since the last line arrived
    dark: bool = None    # digital LDR board: True = too dark. None if not reported


def list_ports():
    """[(device, description)] for the serial ports on this computer."""
    from serial.tools import list_ports as lp
    return [(p.device, p.description) for p in lp.comports()]


class SensorPod:
    def __init__(self, port, opener=None, baud=BAUD, clock=time.monotonic):
        if opener is None:
            import serial
            opener = serial.Serial
        self.port, self._clock = port, clock
        self._serial = opener(port, baud, timeout=1)
        self._lock = threading.Lock()
        self._last_line = None                       # clock time of the last good line
        self._good = {}                              # name -> (value, clock time)
        self._counts = None                          # last (btn, wv) seen
        self._presses = self._waves = 0              # not yet taken
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                raw = self._serial.readline()
                if not raw:
                    continue
                parsed = parse_line(raw.decode("utf-8", errors="ignore").strip())
                if parsed is not None:
                    self._accept(parsed)
        except Exception as exc:                    # unplugged cable, port taken, ...
            self.error = f"Pod connection lost: {exc}"
        finally:
            try:
                self._serial.close()
            except Exception:
                pass

    def _accept(self, p):
        now = self._clock()
        with self._lock:
            self._last_line = now
            for name, value in (("temp_c", p["temp_c"]), ("rh_pct", p["rh_pct"]),
                                ("ldr", p["ldr"]), ("dark", p["dark"])):
                if value is not None:
                    self._good[name] = (value, now)
            counts = (p["btn"], p["wv"])
            if self._counts is not None:
                # A counter that went down means the pod restarted: not a press.
                self._presses += max(0, counts[0] - self._counts[0])
                self._waves += max(0, counts[1] - self._counts[1])
            self._counts = counts

    def connected(self):
        with self._lock:
            return (self._last_line is not None and self.error is None
                    and self._clock() - self._last_line <= STALE_S)

    def reading(self):
        """Latest values, or None if the pod has not been heard from."""
        with self._lock:
            if self._last_line is None:
                return None
            now = self._clock()

            def fresh(name):
                value, at = self._good.get(name, (None, 0))
                return value if value is not None and now - at <= HOLD_LAST_GOOD_S else None

            return PodReading(fresh("temp_c"), fresh("rh_pct"), fresh("ldr"),
                              now - self._last_line, fresh("dark"))

    def take_presses(self, include_waves=False):
        """New Discomfort presses since the last call. Waves count only if asked."""
        with self._lock:
            n = self._presses + (self._waves if include_waves else 0)
            self._presses = self._waves = 0
            return n

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)


_pods = {}


def connect(port):
    """One shared connection per port, so reruns of the dashboard reuse it."""
    pod = _pods.get(port)
    if pod is None or pod.error is not None or not pod._thread.is_alive():
        if pod is not None:
            pod.close()
        pod = _pods[port] = SensorPod(port)
    return pod


def get(port):
    """The open connection for this port, or None."""
    return _pods.get(port)


def disconnect(port):
    pod = _pods.pop(port, None)
    if pod is not None:
        pod.close()
