"""Feature extraction for training. KEEP IN SYNC with firmware/features.py."""
import numpy as np

SAMPLE_HZ = 2000
BANDS = ((50, 150), (150, 300), (300, 600))
DIR_SAMPLES = 10   # last 100 ms at 100 Hz, must match firmware


def piezo_features(window):
    x = np.asarray(window, dtype=float)
    n = len(x)
    med = np.sort(x)[n // 2]                      # same as firmware: half-wave rectify
    x = np.where(x > med, x - med, 0.0)           # around the median (bias-proof)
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


def swing_features(hist, accel_peak_g, swing_start_dps=300):
    """hist rows: [t_ms, gx, gy, gz, accel_mag] (the 'imu' list in a collect-mode shot).
    Same rules as firmware/features.py."""
    h = np.asarray(hist, dtype=float)
    if len(h) == 0:
        return {"swing_speed_dps": 0.0, "peak_accel_g": accel_peak_g, "swing_ms": 0,
                "gx_n": 0.0, "gy_n": 0.0, "gz_n": 0.0}
    mags = np.linalg.norm(h[:, 1:4], axis=1)
    k = int(np.argmax(mags))
    peak = float(mags[k]) or 1.0
    start = len(h) - 1
    while start > 0 and mags[start - 1] >= swing_start_dps:
        start -= 1
    swing_ms = int(h[-1, 0] - h[start, 0]) if mags[-1] >= swing_start_dps else 0
    m = h[-DIR_SAMPLES:, 1:4].mean(axis=0)
    d = m / (float(np.linalg.norm(m)) or 1.0)
    return {"swing_speed_dps": float(mags[k]), "peak_accel_g": accel_peak_g, "swing_ms": swing_ms,
            "gx_n": float(d[0]), "gy_n": float(d[1]), "gz_n": float(d[2])}
