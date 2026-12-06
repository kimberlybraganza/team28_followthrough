"""Physics-informed simulator: what the piezo (and IMU) would record for a ball or tap
landing at any point (u, v) on the racket face, on the frame, or a non-impact trigger.

Why: you have 41 usable real taps and only two labels (sweet / mishit). To learn a
9-zone + frame + miss map you need thousands of examples per zone. The simulator
produces them from a small modal model of the racket, with its free parameters
fitted to your real taps (calibrate.py). It does NOT replace real zone data; it gives
the network a sensible prior that you then check and fine-tune on real taps.

Model (per event)
-----------------
piezo(t) = G * J * [ p_tau * sum_m  c_m * P_m(u, v) * exp(-t/T_m) sin(2 pi f_m t) ]
           + low-frequency hand/body transient
           -> 1st-order high-pass (the 1 MOhm bias network + piezo capacitance)
           -> sampled at 2 kHz with random phase (the ADC has no anti-alias filter)
           -> + ADC noise, quantise, clip at +/-2048, trigger at |x| > 250, keep 256 samples

  J      impulse (N s): taps ~0.02-0.15, real hits ~0.8-3
  p_tau  half-sine contact force of length tau (long on the strings, ~1 ms on the frame)
  P_m    how strongly a hit at (u, v) drives mode m (mode-shape value at the hit point):
           handle  ~62 Hz   everywhere, a bit more toward the tip
           bend1  ~117 Hz   (v - v_node): ~0 at the centre, opposite signs top/bottom
           strings ~273 Hz  largest at the centre, zero on the frame
           torsion ~330 Hz  proportional to u: opposite signs left/right
           bend2  ~445 Hz   another bending shape along v
           hoop  ~1050 Hz   mostly frame hits (aliases to ~950 Hz: the ADC has no anti-alias filter)
  The frequencies come from peaks in your real tap spectra.

IMU (optional features, needs the firmware change in firmware/zone_patch.md):
  an off-centre hit twists the racket about its long axis (roll), proportional to J*u;
  a hit far from the hand pitches it, proportional to J*(distance). We give the gyro
  change at 4, 8, 16, 32 ms after impact, saturating at +/-2000 dps, plus peak accel.
"""
import json
import os

import numpy as np
from scipy.signal import butter, lfilter

from common import ADC_HALF, FS, N, TRIGGER, Z, ZONES, sample_points

FS_INT = 16000
UP = FS_INT // FS
PRE_MS = 4.0
POST_MS = 164.0
L_INT = int((PRE_MS + POST_MS) * FS_INT / 1000)
L2K = L_INT // UP
NFFT = 4096
I0 = int(PRE_MS * FS_INT / 1000)          # impact index at the internal rate
IMU_T_MS = (4, 8, 16, 32)                 # post-impact IMU read times (proposed firmware)
N_IMU = 3 * len(IMU_T_MS) + 1             # d_roll, d_pitch, d_yaw at each time + peak accel

MODE_NAMES = ["handle", "bend1", "strings", "torsion", "bend2", "hoop"]

DEFAULT = {
    "freq_hz": [62.0, 117.0, 273.0, 330.0, 445.0, 1050.0],
    "decay_ms": [22.0, 28.0, 22.0, 16.0, 12.0, 6.0],
    "log_gain": [0.0, 0.0, 0.0, -0.2, -0.5, -0.7],
    "freq_jitter": 0.02,
    "decay_jitter": 0.25,
    "shape_jitter": 0.15,
    "bend_node_v": -0.05,
    "log_base_amp": -0.2,
    "hp_fc": 15.0,
    "noise_sd": 24.0,
    "tap_tau_ms": [2.0, 4.5],
    "hit_tau_ms": [4.0, 6.0],
    "frame_tau_ms": [0.4, 1.2],
    "frame_gain": 2.0,
    "tap_J": [0.02, 0.15],
    "hit_J": [0.8, 3.0],
    "log_G": 3.8,                          # log10 counts per (N s)
    "twist_I": 1.6e-3,                     # kg m^2 about the long axis (incl. hand)
    "pitch_I": 1.5e-2,                     # kg m^2 about the balance point
    "half_width_m": 0.125,
    "cm_to_center_m": 0.16,
    "half_length_m": 0.16,
}

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(HERE, "sim_params.json")


def load_params(path=PARAMS_PATH):
    p = dict(DEFAULT)
    if path and os.path.exists(path):
        with open(path) as f:
            p.update(json.load(f))
    return p


def participation(u, v, is_frame, prm, rng):
    """Mode-shape values P_m at the hit points, shape (n, 6)."""
    r = np.sqrt(u * u + v * v)
    P = np.zeros((len(u), 6))
    P[:, 0] = 0.5 + 0.25 * (v + 1)
    P[:, 1] = v - prm["bend_node_v"]
    P[:, 2] = np.where(is_frame, 0.0, np.cos(0.5 * np.pi * np.clip(r, 0, 1)) ** 1.5)
    P[:, 3] = u
    P[:, 4] = 0.8 * np.sin(1.2 * np.pi * v) + 0.2 * np.abs(u)
    P[:, 5] = 0.1 + 0.25 * r * r + np.where(is_frame, 1.0, 0.0)
    P *= rng.normal(1.0, prm["shape_jitter"], P.shape)
    return P


def _half_sine(tau_s):
    """Unit-area half-sine contact pulses, one row per event, on the internal grid."""
    t = np.arange(NFFT) / FS_INT
    p = np.where(t[None, :] < tau_s[:, None], np.sin(np.pi * t[None, :] / tau_s[:, None]), 0.0)
    p /= p.sum(axis=1, keepdims=True) / FS_INT
    return p


_HP_CACHE = {}


def _highpass(x, fc):
    key = round(float(fc), 3)
    if key not in _HP_CACHE:
        _HP_CACHE[key] = butter(1, fc, "high", fs=FS_INT)
    b, a = _HP_CACHE[key]
    return lfilter(b, a, x, axis=1)


def _render_impacts(u, v, is_frame, kind, J, prm, rng):
    """Internal-rate piezo signal (before ADC) for a batch of ball/tap impacts."""
    n = len(u)
    t = (np.arange(L_INT) - I0) / FS_INT
    tpos = np.clip(t, 0, None)
    step = (t >= 0).astype(float)
    f = np.asarray(prm["freq_hz"])[None, :] * np.exp(rng.normal(0, prm["freq_jitter"], (n, 6)))
    T = np.asarray(prm["decay_ms"])[None, :] / 1000 * np.exp(rng.normal(0, prm["decay_jitter"], (n, 6)))
    g = 10 ** np.asarray(prm["log_gain"])[None, :]
    c = g * participation(u, v, is_frame, prm, rng)
    h = np.zeros((n, L_INT))
    for m in range(6):
        h += c[:, m:m + 1] * np.exp(-tpos[None, :] / T[:, m:m + 1]) * np.sin(2 * np.pi * f[:, m:m + 1] * tpos[None, :])
    # low-frequency transient: the racket/hand moving as a whole, either sign
    T1 = rng.uniform(0.015, 0.06, n)[:, None]
    T2 = rng.uniform(0.002, 0.006, n)[:, None]
    sgn = rng.choice([-1.0, 1.0], n)[:, None]
    base = 10 ** prm["log_base_amp"] * sgn * rng.uniform(0.3, 1.7, (n, 1))
    h += base * (np.exp(-tpos[None, :] / T1) - np.exp(-tpos[None, :] / T2)) * 1.6
    h *= step[None, :]
    lo, hi = np.where(kind[:, None] == 1, prm["hit_tau_ms"], prm["tap_tau_ms"]).T
    tau = rng.uniform(lo, hi) / 1000
    r = np.sqrt(u * u + v * v)
    tau = np.where(is_frame, rng.uniform(*prm["frame_tau_ms"], n) / 1000, tau * (1 - 0.6 * np.clip(r, 0, 1) ** 2))
    p = _half_sine(tau)
    y = np.fft.irfft(np.fft.rfft(h, NFFT, axis=1) * np.fft.rfft(p, NFFT, axis=1), NFFT, axis=1)[:, :L_INT] / FS_INT
    gain = 10 ** prm["log_G"] * J * np.where(is_frame, prm["frame_gain"], 1.0)
    return y * gain[:, None]


def _render_misses(n, prm, rng):
    """Things that cross the trigger without a ball on the face:
    bumps on the handle/throat, electrical steps, slow swing strain ('whoosh')."""
    t = (np.arange(L_INT) - I0) / FS_INT
    tpos = np.clip(t, 0, None)
    step = (t >= 0).astype(float)
    kind = rng.choice(3, n, p=[0.5, 0.25, 0.25])
    y = np.zeros((n, L_INT))
    for i in range(n):
        if kind[i] == 0:     # bump: soft, mostly the handle mode and the body transient
            f0 = prm["freq_hz"][0] * np.exp(rng.normal(0, 0.1))
            T0 = rng.uniform(0.01, 0.04)
            T1, T2 = rng.uniform(0.02, 0.08), rng.uniform(0.004, 0.012)
            a = rng.uniform(300, 1200) * rng.choice([-1, 1])
            y[i] = a * step * (0.6 * np.exp(-tpos / T0) * np.sin(2 * np.pi * f0 * tpos)
                               + rng.uniform(0.5, 1.5) * (np.exp(-tpos / T1) - np.exp(-tpos / T2)) * 2)
        elif kind[i] == 1:   # electrical / connector step
            y[i] = rng.uniform(280, 700) * rng.choice([-1, 1]) * step
        else:                # slow strain from the swing itself
            f0 = rng.uniform(4, 20)
            ph = rng.uniform(0, 2 * np.pi)
            y[i] = rng.uniform(280, 1000) * np.sin(2 * np.pi * f0 * t + ph)
            y[i] -= y[i, 0]
    return y


def _adc(y_int, prm, rng):
    """High-pass, sample at 2 kHz with random phase, add noise, quantise, clip, trigger."""
    n = len(y_int)
    y = _highpass(y_int, prm["hp_fc"])
    phase = rng.integers(0, UP, n)
    idx = phase[:, None] + UP * np.arange(L2K)[None, :]
    x = np.take_along_axis(y, idx, axis=1)
    tt = np.arange(L2K) / FS
    wander = (rng.uniform(0, 20, (n, 1)) * np.sin(2 * np.pi * rng.uniform(3, 30, (n, 1)) * tt[None, :]
                                                  + rng.uniform(0, 6.3, (n, 1))))
    sd = prm["noise_sd"] * rng.uniform(0.75, 1.25, (n, 1))
    x = x + rng.normal(0, 1, x.shape) * sd + wander + rng.normal(0, 12, (n, 1))
    x = np.clip(np.round(x), -ADC_HALF, ADC_HALF - 1)
    over = np.abs(x) > TRIGGER
    trig = np.where(over.any(axis=1), over.argmax(axis=1), L2K)
    ok = trig + N <= L2K
    win = np.zeros((n, N), dtype=np.int16)
    if ok.any():
        j = trig[ok][:, None] + np.arange(N)[None, :]
        win[ok] = np.take_along_axis(x[ok], j, axis=1).astype(np.int16)
    return win, ok, trig


def _imu(u, v, J, is_frame, kind, zone, prm, rng):
    """Post-impact gyro change (roll, pitch, yaw) at IMU_T_MS, plus peak accel (g)."""
    n = len(u)
    x_m = u * prm["half_width_m"]
    d_m = prm["cm_to_center_m"] + v * prm["half_length_m"]
    d_roll = np.degrees(J * x_m / prm["twist_I"])
    d_pitch = np.degrees(J * d_m / prm["pitch_I"])
    d_yaw = rng.normal(0, 0.05, n) * np.abs(d_roll)
    miss = zone == Z["miss"]
    d_roll = np.where(miss, rng.normal(0, 40, n), d_roll)
    d_pitch = np.where(miss, rng.normal(0, 40, n), d_pitch)
    t_hand = rng.uniform(0.03, 0.08, n)
    base = np.where(kind == 1, 400.0, 30.0)
    pre = rng.normal(0, 1, (n, 3)) * base[:, None]
    out = np.zeros((n, N_IMU), dtype=np.float32)
    for k, tm in enumerate(IMU_T_MS):
        s = tm / 1000
        shape = (1 - np.exp(-s / 0.0025)) * np.exp(-s / t_hand)
        for a, dw in enumerate((d_roll, d_pitch, d_yaw)):
            meas = np.clip(pre[:, a] + dw * shape + rng.normal(0, 2.0, n), -2000, 2000)
            out[:, 3 * k + a] = np.round((meas - np.clip(pre[:, a], -2000, 2000)) * 16.4) / 16.4
    acc = 1.0 + 9.0 * J * (1 + 0.5 * np.abs(v)) * np.where(is_frame, 1.5, 1.0) + rng.normal(0, 0.3, n)
    acc = np.where(miss, 1.0 + np.abs(rng.normal(0, 1.0, n)), acc)
    out[:, -1] = np.clip(np.abs(acc), 0, 16)
    return out


def simulate_points(u, v, kind, prm=None, rng=None, J=None, with_imu=False):
    """Render impacts at given face points (used by calibrate.py and the racket maps).
    Returns (piezo windows, triggered mask) or, with_imu=True, (windows, mask, imu)."""
    prm = prm or load_params()
    rng = rng or np.random.default_rng()
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    kind = np.asarray(kind)
    is_frame = np.sqrt(u * u + v * v) > 1.0
    if J is None:
        jlo = np.where(kind == 1, prm["hit_J"][0], prm["tap_J"][0])
        jhi = np.where(kind == 1, prm["hit_J"][1], prm["tap_J"][1])
        J = np.exp(rng.uniform(np.log(jlo), np.log(jhi)))
    y = _render_impacts(u, v, is_frame, kind, J, prm, rng)
    win, ok, _ = _adc(y, prm, rng)
    if with_imu:
        from common import zone_of
        return win, ok, _imu(u, v, J, is_frame, kind, zone_of(u, v), prm, rng)
    return win, ok


def simulate(counts, prm=None, rng=None, kind_p_hit=0.5, max_rounds=40):
    """Generate triggered events.

    counts: dict zone_name -> how many, or an int (= that many of every zone).
    kind_p_hit: share of real-ball 'hit' events (vs gentle 'tap' events).
    Returns dict with piezo (n,256) int16, imu (n,13), zone, coarse, u, v, kind, J, trig.
    """
    prm = prm or load_params()
    rng = rng or np.random.default_rng()
    if isinstance(counts, int):
        counts = {z: counts for z in ZONES}
    need = {Z[k]: int(c) for k, c in counts.items() if c > 0}
    parts = []
    for _ in range(max_rounds):
        want = [z for z, c in need.items() if c > 0]
        if not want:
            break
        zone = np.concatenate([np.full(int(need[z] * 1.6) + 8, z) for z in want])
        u, v = sample_points(zone, rng)
        is_frame = zone == Z["frame"]
        is_miss = zone == Z["miss"]
        kind = (rng.random(len(zone)) < kind_p_hit).astype(int)
        jlo = np.where(kind == 1, prm["hit_J"][0], prm["tap_J"][0])
        jhi = np.where(kind == 1, prm["hit_J"][1], prm["tap_J"][1])
        J = np.exp(rng.uniform(np.log(jlo), np.log(jhi)))
        y = np.zeros((len(zone), L_INT))
        hit = ~is_miss
        if hit.any():
            y[hit] = _render_impacts(u[hit], v[hit], is_frame[hit], kind[hit], J[hit], prm, rng)
        if is_miss.any():
            y[is_miss] = _render_misses(int(is_miss.sum()), prm, rng)
            J[is_miss] = 0.0
        win, ok, trig = _adc(y, prm, rng)
        imu = _imu(u, v, J, is_frame, kind, zone, prm, rng)
        keep = []
        for z in want:
            idx = np.nonzero(ok & (zone == z))[0][: need[z]]
            need[z] -= len(idx)
            keep.append(idx)
        keep = np.concatenate(keep)
        parts.append({"piezo": win[keep], "imu": imu[keep], "zone": zone[keep], "u": u[keep],
                      "v": v[keep], "kind": kind[keep], "J": J[keep], "trig": trig[keep]})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    from common import coarse_of
    out["coarse"] = coarse_of(out["zone"])
    short = {ZONES[z]: c for z, c in need.items() if c > 0}
    if short:
        print("simulate: could not trigger enough events for", short)
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    d = simulate(200, rng=np.random.default_rng(0))
    print("generated", len(d["zone"]), "events in %.1fs" % (time.time() - t0))
    for z in range(len(ZONES)):
        m = d["zone"] == z
        pk = np.abs(d["piezo"][m]).max(1)
        print("%-14s n=%4d  peak median %5.0f  clipped %3.0f%%" % (ZONES[z], m.sum(), np.median(pk), 100 * np.mean(pk >= 2047)))
