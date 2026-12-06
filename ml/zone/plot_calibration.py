"""Figure: real taps vs calibrated simulator (spectra + example waveforms).

    python plot_calibration.py --data ../../data/labeled --out ../results/zone
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import calibrate as C
import simulate as sim
from common import FS, load_real

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
REAL_C, SIM_C = "#257de0", "#f47230"   # categorical slots 1, 2


def med_spec(x):
    x = np.asarray(x, float)
    x = x - x.mean(1, keepdims=True)
    P = np.abs(np.fft.rfft(x * np.hanning(256), axis=1)) ** 2
    P /= P.sum(1, keepdims=True)
    return np.median(P, 0)


def main(data, out):
    os.makedirs(out, exist_ok=True)
    real = load_real(data)
    prm = sim.load_params()
    rng = np.random.default_rng(5)
    n = 600
    (us, vs), (um, vm) = C.proxy_points(rng, n)
    ws, oks = sim.simulate_points(us, vs, np.zeros(n, int), prm, rng)
    wm, okm = sim.simulate_points(um, vm, np.zeros(n, int), prm, rng)
    f = np.fft.rfftfreq(256, 1 / FS)
    t = np.arange(256) / FS * 1000
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    for i, (lab, simw) in enumerate([("sweet", ws[oks]), ("mishit", wm[okm])]):
        r = real["piezo"][real["label"] == lab]
        a = ax[i, 0]
        a.semilogy(f, med_spec(r), color=REAL_C, lw=2, label="real taps (n=%d)" % len(r))
        a.semilogy(f, med_spec(simw), color=SIM_C, lw=2, ls="--", label="simulator (n=%d)" % len(simw))
        a.set_ylim(1e-5, 1)
        a.set_xlim(0, 1000)
        a.set_title("%s: median power spectrum" % ("Real 'sweet' vs simulated centre taps" if lab == "sweet"
                                                  else "Real 'mishit' vs simulated near-frame/frame taps"),
                    fontsize=11, color=INK, loc="left")
        a.set_xlabel("frequency (Hz)", color=MUTED)
        a.set_ylabel("share of power", color=MUTED)
        a.legend(frameon=False)
        a.grid(color=GRID, lw=0.6)
        b = ax[i, 1]
        for k in range(3):
            b.plot(t, r[k * 3], color=REAL_C, lw=0.9, alpha=0.8, label="real" if k == 0 else None)
            b.plot(t, simw[k], color=SIM_C, lw=0.9, alpha=0.8, ls="--", label="simulated" if k == 0 else None)
        b.set_xlim(0, 80)
        b.set_title("%s: example captures (first 80 ms)" % lab, fontsize=11, color=INK, loc="left")
        b.set_xlabel("ms after trigger", color=MUTED)
        b.set_ylabel("ADC counts", color=MUTED)
        b.legend(frameon=False)
        b.grid(color=GRID, lw=0.6)
    for a in ax.flat:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    plt.tight_layout()
    path = os.path.join(out, "sim_vs_real.png")
    plt.savefig(path, dpi=130)
    print("wrote", path)
    fit = json.load(open(sim.PARAMS_PATH)).get("_fit", {})
    print("calibration loss: start %.3f -> final %.3f" % (fit.get("start", np.nan), fit.get("final", np.nan)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data/labeled")
    ap.add_argument("--out", default="../results/zone")
    a = ap.parse_args()
    main(a.data, a.out)
