"""Impact-zone features on the ESP32 (MicroPython).

KEEP IN SYNC with ml/zone/zfeatures.py (run ml/zone/check_zone_parity.py after any change).
Self-contained: has its own FFT so it does not depend on features.py internals.
Cost: one extra 256-point FFT per shot (~tens of ms without ulab), fine between shots.
"""
import math

FS = 2000
N = 256
ZBANDS = ((8, 40), (40, 90), (90, 150), (150, 250), (250, 300), (300, 400), (400, 600), (600, 1000))
PIEZO_NAMES = (["zb_%d_%d" % b for b in ZBANDS]
               + ["z_logpeak", "z_tpeak_ms", "z_centroid", "z_early_late", "z_zc32", "z_s0", "z_m4", "z_m8", "z_clip"])
IMU_T_MS = (4, 8, 16, 32)
IMU_NAMES = ["d_%s_%dms" % (ax, t) for t in IMU_T_MS for ax in ("roll", "pitch", "yaw")] + ["peak_accel_g"]
HANN = [0.5 - 0.5 * math.cos(2 * math.pi * i / N) for i in range(N)]

try:
    from ulab import numpy as np
    HAVE_ULAB = True
except ImportError:
    HAVE_ULAB = False


def _fft_py(x):
    n = len(x)
    re = [float(v) for v in x]
    im = [0.0] * n
    j = 0
    for i in range(1, n):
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
    if HAVE_ULAB:
        r = np.fft.fft(np.array(x, dtype=np.float))
        if isinstance(r, tuple):
            re, im = r
        else:
            re, im = np.real(r), np.imag(r)
    else:
        re, im = _fft_py(x)
    return [float(re[k] * re[k] + im[k] * im[k]) for k in range(N // 2)]


def _sign(v):
    return 1 if v > 0 else (-1 if v < 0 else 0)


def piezo_zone_features(window):
    """window: the 256 piezo samples from Piezo.capture(). Returns a dict (PIEZO_NAMES)."""
    x = window
    peak = 0
    ipk = 0
    for i in range(N):
        a = abs(x[i])
        if a > peak:
            peak, ipk = a, i
    peak = float(peak) or 1.0
    mean = sum(x) / N
    xc = [v - mean for v in x]
    p = _power([xc[i] * HANN[i] for i in range(N)])
    hz = FS / N
    total = sum(p[1:]) or 1.0
    f = {}
    for lo, hi in ZBANDS:
        e = 0.0
        for k in range(N // 2):
            if lo <= k * hz < hi:
                e += p[k]
        f["zb_%d_%d" % (lo, hi)] = math.log10(e / total + 1e-6)
    f["z_logpeak"] = math.log10(peak)
    f["z_tpeak_ms"] = ipk * 1000 / FS
    c = 0.0
    for k in range(1, N // 2):
        c += p[k] * k * hz
    f["z_centroid"] = c / total
    e1 = 1.0
    for i in range(32):
        e1 += xc[i] * xc[i]
    e2 = 1.0
    for i in range(32, 128):
        e2 += xc[i] * xc[i]
    f["z_early_late"] = math.log10(e1 / e2)
    zc = 0
    prev = _sign(xc[0])
    for i in range(1, 64):
        s = _sign(xc[i])
        if s * prev < 0:
            zc += 1
        prev = s
    f["z_zc32"] = float(zc)
    f["z_s0"] = 1.0 if x[0] >= 0 else -1.0
    f["z_m4"] = (sum(x[:8]) / 8) / peak
    f["z_m8"] = (sum(x[:16]) / 16) / peak
    f["z_clip"] = sum(1 for v in x if abs(v) >= 2040) / N
    return f


def imu_zone_features(g_pre, g_post, accel_peak_g, roll_axis=0, pitch_axis=1, yaw_axis=2,
                      roll_sign=1, pitch_sign=1):
    """g_pre: gyro (x, y, z) dps read at the trigger; g_post: list of 4 gyro reads at 4/8/16/32 ms.
    Axis mapping depends on how the box is mounted (see docs/zone_detection.md, 'IMU axes')."""
    f = {}
    for t, g in zip(IMU_T_MS, g_post):
        f["d_roll_%dms" % t] = roll_sign * (g[roll_axis] - g_pre[roll_axis])
        f["d_pitch_%dms" % t] = pitch_sign * (g[pitch_axis] - g_pre[pitch_axis])
        f["d_yaw_%dms" % t] = g[yaw_axis] - g_pre[yaw_axis]
    f["peak_accel_g"] = min(16.0, accel_peak_g)
    return f
