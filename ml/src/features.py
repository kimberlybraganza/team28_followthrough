"""Feature extraction for training. KEEP IN SYNC with firmware/features.py."""
import numpy as np

SAMPLE_HZ = 2000
BANDS = ((50, 150), (150, 300), (300, 600))


def piezo_features(window):
    x = np.asarray(window, dtype=float)
    n = len(x)
    spec = np.abs(np.fft.fft(x))[: n // 2]
    freqs = np.arange(n // 2) * SAMPLE_HZ / n
    total = float(np.sum(spec ** 2)) or 1.0
    feats = {}
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        feats["band_%d_%d" % (lo, hi)] = float(np.sum(spec[m] ** 2)) / total
    peak = float(np.max(np.abs(x))) or 1.0
    idx = np.nonzero(np.abs(x) > 0.2 * peak)[0]
    feats["decay_ms"] = float(idx[-1] if len(idx) else 0) * 1000 / SAMPLE_HZ
    return feats


def swing_features(gyro_hist, accel_peak_g, swing_ms):
    g = np.asarray(gyro_hist, dtype=float)
    speed = float(np.max(np.linalg.norm(g, axis=1))) if len(g) else 0.0
    return {"swing_speed_dps": speed, "peak_accel_g": accel_peak_g, "swing_ms": swing_ms}
