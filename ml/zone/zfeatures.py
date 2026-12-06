"""Features for impact-zone models. KEEP IN SYNC with firmware/zone_features.py
(check with check_zone_parity.py).

Piezo features (all cheap enough for the ESP32, computed after the existing FFT):
  zb_<lo>_<hi>   log10 share of energy in 8 bands (mean removed, Hann window)
  z_logpeak      log10 of the largest |sample|
  z_tpeak_ms     when the largest |sample| happens
  z_centroid     spectral centroid, Hz
  z_early_late   log10( energy 0-16 ms / energy 16-64 ms )  (how fast it rings down)
  z_zc32         zero crossings in the first 32 ms (a rough dominant frequency)
  z_s0           sign of the trigger sample (+1 / -1)
  z_m4, z_m8     signed mean of the first 4 / 8 ms divided by the peak
  z_clip         share of samples at the ADC rails

IMU features (only with the post-impact IMU firmware patch): see IMU_NAMES.
"""
import math

import numpy as np

FS = 2000
N = 256
ZBANDS = ((8, 40), (40, 90), (90, 150), (150, 250), (250, 300), (300, 400), (400, 600), (600, 1000))
PIEZO_NAMES = (["zb_%d_%d" % b for b in ZBANDS]
               + ["z_logpeak", "z_tpeak_ms", "z_centroid", "z_early_late", "z_zc32", "z_s0", "z_m4", "z_m8", "z_clip"])
IMU_NAMES = (["d_%s_%dms" % (ax, t) for t in (4, 8, 16, 32) for ax in ("roll", "pitch", "yaw")]
             + ["peak_accel_g"])
HANN = np.array([0.5 - 0.5 * math.cos(2 * math.pi * i / N) for i in range(N)])
_FREQ = np.arange(N // 2) * FS / N


def piezo_zone_features(window):
    x = np.asarray(window, dtype=float)
    peak = float(np.max(np.abs(x))) or 1.0
    xc = x - x.mean()
    p = np.abs(np.fft.fft(xc * HANN)[: N // 2]) ** 2
    total = float(p[1:].sum()) or 1.0
    f = []
    for lo, hi in ZBANDS:
        m = (_FREQ >= lo) & (_FREQ < hi)
        f.append(math.log10(float(p[m].sum()) / total + 1e-6))
    f.append(math.log10(peak))
    f.append(float(np.argmax(np.abs(x))) * 1000 / FS)
    f.append(float((p[1:] * _FREQ[1:]).sum()) / total)
    e_early = float(np.sum(xc[:32] ** 2)) + 1.0
    e_late = float(np.sum(xc[32:128] ** 2)) + 1.0
    f.append(math.log10(e_early / e_late))
    s = np.sign(xc[:64])
    f.append(float(np.sum(s[1:] * s[:-1] < 0)))
    f.append(1.0 if x[0] >= 0 else -1.0)
    f.append(float(np.mean(x[:8])) / peak)
    f.append(float(np.mean(x[:16])) / peak)
    f.append(float(np.mean(np.abs(x) >= 2040)))
    return f


def batch_piezo(piezo):
    """Vectorised version of piezo_zone_features for (n, 256) arrays (same numbers)."""
    x = np.asarray(piezo, dtype=float)
    n = len(x)
    peak = np.abs(x).max(1)
    peak[peak == 0] = 1.0
    xc = x - x.mean(1, keepdims=True)
    p = np.abs(np.fft.fft(xc * HANN[None, :], axis=1)[:, : N // 2]) ** 2
    total = p[:, 1:].sum(1)
    total[total == 0] = 1.0
    cols = []
    for lo, hi in ZBANDS:
        m = (_FREQ >= lo) & (_FREQ < hi)
        cols.append(np.log10(p[:, m].sum(1) / total + 1e-6))
    cols.append(np.log10(peak))
    cols.append(np.abs(x).argmax(1) * 1000 / FS)
    cols.append((p[:, 1:] * _FREQ[None, 1:]).sum(1) / total)
    cols.append(np.log10((np.sum(xc[:, :32] ** 2, 1) + 1) / (np.sum(xc[:, 32:128] ** 2, 1) + 1)))
    s = np.sign(xc[:, :64])
    cols.append(np.sum(s[:, 1:] * s[:, :-1] < 0, 1).astype(float))
    cols.append(np.where(x[:, 0] >= 0, 1.0, -1.0))
    cols.append(x[:, :8].mean(1) / peak)
    cols.append(x[:, :16].mean(1) / peak)
    cols.append(np.mean(np.abs(x) >= 2040, 1))
    return np.stack(cols, 1).astype(np.float32)


def log_spectrum(piezo):
    """(n, 128) log10 power shares of the Hann-windowed, mean-removed window (for the MLP)."""
    x = np.asarray(piezo, dtype=float)
    xc = x - x.mean(1, keepdims=True)
    p = np.abs(np.fft.fft(xc * HANN[None, :], axis=1)[:, : N // 2]) ** 2
    p /= p[:, 1:].sum(1, keepdims=True) + 1e-9
    return np.log10(p + 1e-7).astype(np.float32)


def wave_small(piezo, keep=64):
    """First `keep` samples (32 ms), scaled to about -1..1, for models that look at the raw shape."""
    x = np.asarray(piezo, dtype=np.float32)[:, :keep]
    pk = np.abs(x).max(1, keepdims=True)
    pk[pk == 0] = 1
    return x / pk
