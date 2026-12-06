"""Fit the simulator's free parameters to your real taps (system identification).

    python calibrate.py --data ../../data/labeled            # fit on all real taps, save sim_params.json
    python calibrate.py --data ../../data/labeled --fold A   # fit on half A only (for an honest test on half B)

Targets (medians over shots): energy share in 8 frequency bands, peak size, time of the peak.
  real 'sweet' taps   <->  simulated taps in the centre cell
  real 'mishit' taps  <->  simulated taps near the frame (r 0.65-1.0) and on the frame
Free parameters (14): 6 modal gains, low-frequency transient gain, overall gain, tap contact time,
noise level, frame gain, frame contact time, ring-down time (all modes, and the string mode). Fitted with a small evolution strategy.
"""
import argparse
import json
import os
import time

import numpy as np

import simulate as sim
from common import FS, load_real

BANDS = ((0, 40), (40, 90), (90, 150), (150, 250), (250, 300), (300, 400), (400, 600), (600, 1001))
FREQ = np.fft.rfftfreq(256, 1 / FS)
WIN = np.hanning(256)


def summary(piezo):
    """Per-class summary vector: 8 log band shares, log10 peak, peak time (ms)."""
    x = np.asarray(piezo, float)
    x = x - x.mean(axis=1, keepdims=True)
    P = np.abs(np.fft.rfft(x * WIN, axis=1)) ** 2
    P /= P.sum(axis=1, keepdims=True) + 1e-12
    bands = np.stack([P[:, (FREQ >= lo) & (FREQ < hi)].sum(1) for lo, hi in BANDS], 1)
    pk = np.abs(x).max(1)
    tpk = np.abs(x).argmax(1) / FS * 1000
    return np.concatenate([np.log10(np.median(bands, 0) + 1e-6), [np.log10(np.median(pk)), np.median(tpk)]])


def split_fold(real, fold):
    idx = np.arange(len(real["label"]))
    keep = np.zeros(len(idx), bool)
    for lab in ("sweet", "mishit"):
        m = np.nonzero(real["label"] == lab)[0]
        if fold == "A":
            keep[m[0::2]] = True
        elif fold == "B":
            keep[m[1::2]] = True
        else:
            keep[m] = True
    return keep


def proxy_points(rng, n):
    """Simulated stand-ins for the real tap sessions."""
    # sweet: centre cell
    us = rng.uniform(-1 / 3, 1 / 3, n)
    vs = rng.uniform(-1 / 3, 1 / 3, n)
    # mishit: near the frame on the strings (60%) or on the frame (40%), anywhere around
    th = rng.uniform(0, 2 * np.pi, n)
    r = np.where(rng.random(n) < 0.6, rng.uniform(0.65, 1.0, n), rng.uniform(1.0, 1.15, n))
    return (us, vs), (r * np.cos(th), r * np.sin(th))


THETA_KEYS = ["g_handle", "g_bend1", "g_strings", "g_torsion", "g_bend2", "g_hoop",
              "base", "G", "tau", "noise", "frame_gain", "frame_tau", "decay", "decay_strings"]
DEFAULT_TAU = list(sim.DEFAULT["tap_tau_ms"])
DEFAULT_FTAU = list(sim.DEFAULT["frame_tau_ms"])
DEFAULT_DECAY = list(sim.DEFAULT["decay_ms"])


def theta0_of(base):
    return np.array(list(base["log_gain"]) + [base["log_base_amp"], base["log_G"], 0.0,
                    np.log(base["noise_sd"]), np.log(base["frame_gain"]), 0.0, 0.0, 0.0])


def theta_to_params(theta, base):
    p = dict(base)
    p["log_gain"] = list(map(float, theta[:6]))
    p["log_base_amp"] = float(theta[6])
    p["log_G"] = float(theta[7])
    s = float(np.exp(np.clip(theta[8], -1.5, 1.5)))
    p["tap_tau_ms"] = [DEFAULT_TAU[0] * s, DEFAULT_TAU[1] * s]
    p["noise_sd"] = float(np.exp(np.clip(theta[9], np.log(8), np.log(60))))
    p["frame_gain"] = float(np.exp(np.clip(theta[10], -1, 2.5)))
    s = float(np.exp(np.clip(theta[11], -1.5, 1.5)))
    p["frame_tau_ms"] = [DEFAULT_FTAU[0] * s, DEFAULT_FTAU[1] * s]
    d = np.exp(np.clip(theta[12], -1.2, 1.2)) * np.array(DEFAULT_DECAY)
    d[2] *= float(np.exp(np.clip(theta[13], -1.2, 1.5)))
    p["decay_ms"] = list(map(float, d))
    return p


def objective_factory(target_s, target_m, n=250, seed=0):
    base = sim.load_params(None)
    w = np.array([1.0] * 8 + [3.0, 0.03])

    def f(theta):
        prm = theta_to_params(theta, base)
        rng = np.random.default_rng(seed)
        (us, vs), (um, vm) = proxy_points(rng, n)
        ws, oks = sim.simulate_points(us, vs, np.zeros(n, int), prm, rng)
        wm, okm = sim.simulate_points(um, vm, np.zeros(n, int), prm, rng)
        if oks.sum() < 20 or okm.sum() < 20:
            return 50.0
        es = summary(ws[oks]) - target_s
        em = summary(wm[okm]) - target_m
        # also ask that a decent share of gentle centre taps still trigger
        trig_pen = max(0.0, 0.5 - oks.mean()) * 4
        return float(np.sum(w * es ** 2) + np.sum(w * em ** 2) + trig_pen)

    return f, base


def calibrate(real, fold="all", iters=30, verbose=True):
    keep = split_fold(real, fold)
    s = real["piezo"][keep & (real["label"] == "sweet")]
    m = real["piezo"][keep & (real["label"] == "mishit")]
    ts, tm = summary(s), summary(m)
    f, base = objective_factory(ts, tm)
    theta0 = theta0_of(base)
    t0 = time.time()
    start = f(theta0)
    print("fold %s: %d sweet, %d mishit real taps; start loss %.4f" % (fold, len(s), len(m), start))
    # simple (mu, lambda) evolution strategy: robust to the step-like objective
    # (events switch in and out of the trigger as parameters change)
    rng = np.random.default_rng(1)
    mean, sigma, lam, mu = theta0.copy(), 0.35, 16, 4
    best, best_f, hist = theta0.copy(), start, [start]
    for gen in range(iters):
        cand = mean[None, :] + sigma * rng.normal(size=(lam, len(mean)))
        fs = np.array([f(c) for c in cand])
        order = np.argsort(fs)
        if fs[order[0]] < best_f:
            best, best_f = cand[order[0]].copy(), float(fs[order[0]])
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        mean = (w[:, None] * cand[order[:mu]]).sum(0) / w.sum()
        sigma = max(0.03, sigma * (0.93 if fs[order[0]] > best_f - 1e-9 else 0.98))
        hist.append(best_f)
        if verbose and (gen + 1) % 5 == 0:
            print("  gen %3d  best loss %.4f  sigma %.3f  (%.0fs)" % (gen + 1, best_f, sigma, time.time() - t0))
    prm = theta_to_params(best, base)
    print("fold %s: final loss %.4f (start %.4f)" % (fold, best_f, start))
    return prm, {"start": start, "final": best_f, "history": hist, "n_sweet": int(len(s)),
                 "n_mishit": int(len(m)), "theta": dict(zip(THETA_KEYS, map(float, best)))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data/labeled")
    ap.add_argument("--fold", default="all", choices=["all", "A", "B"])
    ap.add_argument("--iters", type=int, default=30, help="ES generations (16 sims each)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    real = load_real(args.data)
    prm, info = calibrate(real, args.fold, args.iters)
    out = args.out or (sim.PARAMS_PATH if args.fold == "all" else
                       os.path.join(sim.HERE, "sim_params_fold%s.json" % args.fold))
    keys = ["log_gain", "log_base_amp", "log_G", "tap_tau_ms", "noise_sd", "frame_gain", "frame_tau_ms", "decay_ms"]
    with open(out, "w") as f:
        json.dump({k: prm[k] for k in keys} | {"_fit": {k: info[k] for k in ("start", "final", "n_sweet", "n_mishit", "history")}},
                  f, indent=2)
    print("wrote", out)
