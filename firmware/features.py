"""Feature extraction on the ESP32.

KEEP IN SYNC with ml/src/features.py: same bands, same math.
Uses ulab's FFT if the firmware has it, otherwise a slow pure-Python DFT for testing.
"""
import math

SAMPLE_HZ = 2000
BANDS = ((50, 150), (150, 300), (300, 600))

try:
    from ulab import numpy as np
    HAVE_ULAB = True
except ImportError:
    HAVE_ULAB = False


def _spectrum(x):
    n = len(x)
    if HAVE_ULAB:
        re, im = np.fft.fft(np.array(x, dtype=np.float))
        return [math.sqrt(re[k] ** 2 + im[k] ** 2) for k in range(n // 2)]
    out = []
    for k in range(n // 2):  # slow fallback, fine for bench tests only
        r = sum(x[i] * math.cos(2 * math.pi * k * i / n) for i in range(n))
        im = sum(x[i] * math.sin(2 * math.pi * k * i / n) for i in range(n))
        out.append(math.sqrt(r * r + im * im))
    return out


def piezo_features(window):
    """Normalized band energies + decay time of the vibration."""
    n = len(window)
    spec = _spectrum(window)
    hz_per_bin = SAMPLE_HZ / n
    total = sum(s * s for s in spec) or 1.0
    feats = {}
    for lo, hi in BANDS:
        e = sum(spec[k] ** 2 for k in range(len(spec)) if lo <= k * hz_per_bin < hi)
        feats["band_%d_%d" % (lo, hi)] = e / total
    peak = max(abs(v) for v in window) or 1
    last = 0
    for i, v in enumerate(window):
        if abs(v) > 0.2 * peak:
            last = i
    feats["decay_ms"] = last * 1000 / SAMPLE_HZ
    return feats


def swing_features(gyro_hist, accel_peak_g, swing_ms):
    """gyro_hist: list of (gx, gy, gz) before impact."""
    speed = max(math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) for g in gyro_hist) if gyro_hist else 0
    return {"swing_speed_dps": speed, "peak_accel_g": accel_peak_g, "swing_ms": swing_ms}
