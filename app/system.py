"""Small, dependency-free Pi health readouts for the status bar."""
import os
import subprocess
import time

_boot = time.time()
_throttle_cache = (0.0, None)


def _read(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def cpu_temp_c():
    raw = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(raw) / 1000, 1) if raw and raw.isdigit() else None


def mem_used_pct():
    info = _read("/proc/meminfo")
    if not info:
        return None
    vals = {l.split(":")[0]: int(l.split()[1]) for l in info.splitlines() if ":" in l}
    total, avail = vals.get("MemTotal"), vals.get("MemAvailable")
    return round(100 * (1 - avail / total), 1) if total and avail else None


def load_pct():
    try:
        return round(100 * os.getloadavg()[0] / (os.cpu_count() or 1), 1)
    except OSError:
        return None


def throttled():
    """True if the Pi reports under-voltage / throttling (vcgencmd), None if unknown."""
    global _throttle_cache
    now = time.time()
    if now - _throttle_cache[0] < 10:
        return _throttle_cache[1]
    result = None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1).stdout
        result = int(out.strip().split("=")[1], 16) & 0x7 != 0
    except Exception:
        pass
    _throttle_cache = (now, result)
    return result


def device_name():
    raw = _read("/proc/device-tree/model")
    return raw.strip("\x00") if raw else "Generic Linux host"


def snapshot():
    return {
        "device": device_name(),
        "cpu_temp_c": cpu_temp_c(),
        "load_pct": load_pct(),
        "mem_pct": mem_used_pct(),
        "throttled": throttled(),
        "uptime_s": int(time.time() - _boot),
    }
