"""Feature extraction on the ESP32.

KEEP IN SYNC with ml/src/features.py: same bands, same math.
Uses ulab's FFT if the firmware has it, otherwise a pure-Python radix-2 FFT
(~tens of ms for 256 points on the ESP32, fast enough between shots).
"""
import math

SAMPLE_HZ = 2000
BANDS = ((50, 150), (150, 300), (300, 600))

try:
    from ulab import numpy as np
    HAVE_ULAB = True
except ImportError:
    HAVE_ULAB = False


def _fft_py(x):
    """In-place iterative radix-2 FFT. len(x) must be a power of 2."""
    n = len(x)
    re = [float(v) for v in x]
    im = [0.0] * n
    j = 0
    for i in range(1, n):                       # bit-reversal permutation
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
    size = 2
    while size <= n:
        half = size // 2
        ang = -2 * math.pi / size
        wr, wi = math.cos(ang), math.sin(ang)
        for start in range(0, n, size):
            cr, ci = 1.0, 0.0
            for k in range(half):
                a = start + k
                b = a + half
                tr = cr * re[b] - ci * im[b]
                ti = cr * im[b] + ci * re[b]
                re[b] = re[a] - tr
                im[b] = im[a] - ti
                re[a] += tr
                im[a] += ti
                cr, ci = cr * wr - ci * wi, cr * wi + ci * wr
        size *= 2
    return re, im


def _power(x):
    """Power spectrum |X[k]|^2 for k = 0 .. n/2-1."""
    n = len(x)
    if HAVE_ULAB:
        r = np.fft.fft(np.array(x, dtype=np.float))
        if isinstance(r, tuple):                # older ulab: (real, imag)
            re, im = r
        else:                                   # complex-enabled ulab
            re, im = np.real(r), np.imag(r)
    else:
        re, im = _fft_py(x)
    return [float(re[k] * re[k] + im[k] * im[k]) for k in range(n // 2)]


def piezo_features(window):
    """Normalized band energies + decay time of the vibration.

    The window is half-wave rectified around its median first, so the features
    look the same whether or not the 1.65 V bias is connected (with the bias
    missing, the ADC only sees the positive half of the vibration).
    """
    n = len(window)
    med = sorted(window)[n // 2]
    window = [v - med if v > med else 0 for v in window]
    p = _power(window)
    hz_per_bin = SAMPLE_HZ / n
    total = sum(p) or 1.0
    feats = {}
    for lo, hi in BANDS:
        e = 0.0
        for k in range(len(p)):
            if lo <= k * hz_per_bin < hi:
                e += p[k]
        feats["band_%d_%d" % (lo, hi)] = e / total
    peak = max(abs(v) for v in window) or 1
    last = 0
    for i, v in enumerate(window):
        if abs(v) > 0.2 * peak:
            last = i
    feats["decay_ms"] = last * 1000 / SAMPLE_HZ
    return feats


DIR_SAMPLES = 10   # last 100 ms at 100 Hz, must match ml/src/features.py


def swing_features(hist, accel_peak_g, swing_start_dps=300):
    """hist: list of (t_ms, gx, gy, gz, accel_mag) before impact, oldest first.

    swing_speed_dps = peak gyro magnitude
    swing_ms        = time from when the gyro first passed swing_start_dps
                      (in the run leading up to impact) until impact
    gx_n, gy_n, gz_n = gyro axes at the peak, divided by the peak magnitude (-1..1).
                      They say WHICH WAY the racket was rotating, which is what
                      separates forehand from backhand and serve.
    """
    if not hist:
        return {"swing_speed_dps": 0.0, "peak_accel_g": accel_peak_g, "swing_ms": 0,
                "gx_n": 0.0, "gy_n": 0.0, "gz_n": 0.0}
    mags = [math.sqrt(h[1] * h[1] + h[2] * h[2] + h[3] * h[3]) for h in hist]
    k = 0
    for n in range(len(mags)):
        if mags[n] > mags[k]:
            k = n
    peak = mags[k] or 1.0
    start = len(hist) - 1
    while start > 0 and mags[start - 1] >= swing_start_dps:
        start -= 1
    swing_ms = hist[-1][0] - hist[start][0] if mags[-1] >= swing_start_dps else 0
    # direction = average gyro over the last DIR_SAMPLES samples (~100 ms) before impact
    sx = sy = sz = 0.0
    for h in hist[-DIR_SAMPLES:]:
        sx += h[1]; sy += h[2]; sz += h[3]
    norm = math.sqrt(sx * sx + sy * sy + sz * sz) or 1.0
    return {"swing_speed_dps": mags[k], "peak_accel_g": accel_peak_g, "swing_ms": swing_ms,
            "gx_n": sx / norm, "gy_n": sy / norm, "gz_n": sz / norm}
