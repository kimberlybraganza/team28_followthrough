"""Collect every result into one readable file: ml/results/SUMMARY.md

    python summarize.py --results ../results --data ../../data/labeled
"""
import argparse
import json
import os
import time

import numpy as np

from common import load_real


def jload(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def pct(x):
    return "-" if x is None else "%.0f%%" % (100 * x)


def main(a):
    R = a.results
    S = jload(os.path.join(R, "zone", "metrics.json")) or {}
    cnn = {k: jload(os.path.join(R, "zone_cnn_" + k, "metrics.json"))
           for k in ("piezo", "piezo_imu", "foldA", "foldB")}
    sim = jload(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_params.json")) or {}
    L = ["# Impact-zone results", "", "Generated %s by `ml/zone/summarize.py`. Everything ran on the CPU." % time.ctime(), ""]

    # ---------------------------------------------------------------- real taps
    L += ["## 1. Real taps: sweet vs mishit (the only real check so far)", "",
          "41 taps (21 sweet, 20 mishit, one player). Split into halves A/B by alternating taps; every model is "
          "trained (and the simulator calibrated) on one half and tested on the other, so no test tap is ever seen.", "",
          "| Model | Correct | Accuracy | 95% CI |", "|---|---|---|---|"]
    rt = S.get("real_taps", {})
    n_real = rt.get("n", 41)
    names = [("real_only_tree_old4", "Today: depth-4 tree on the 4 old features (real labels only)"),
             ("real_only_aug_hgb", "Real labels x40 augmented, new features (boosted trees)"),
             ("sim_only_hgb", "Simulator only, zero real labels (boosted trees)"),
             ("sim_only_mlp", "Simulator only (MLP)"),
             ("sim_plus_aug_real", "Simulator + augmented real taps (boosted trees)")]
    for k, label in names:
        if k in rt:
            c = int(round(rt[k]["acc"] * n_real))
            lo, hi = rt[k]["ci95"]
            L.append("| %s | %d/%d | %s | %s-%s |" % (label, c, n_real, pct(rt[k]["acc"]), pct(lo), pct(hi)))
    if cnn["foldA"] and cnn["foldB"] and "real" in cnn["foldA"] and "real" in cnn["foldB"]:
        for stage, label in (("before", "NumPy CNN, simulator only"), ("after", "NumPy CNN, simulator + fine-tuned on real taps (partial-label loss)")):
            c = cnn["foldA"]["real"][stage]["correct"] + cnn["foldB"]["real"][stage]["correct"]
            n = cnn["foldA"]["real"][stage]["n"] + cnn["foldB"]["real"][stage]["n"]
            lo, hi = wilson(c, n)
            L.append("| %s | %d/%d | %s | %s-%s |" % (label, c, n, pct(c / n), pct(lo), pct(hi)))
    L += ["", "With 41 taps the intervals overlap, so differences of a few taps are not proof. Sweet and mishit "
          "were recorded in different sessions, which could flatter every row.", ""]
    if "sim_zone_predictions" in rt:
        L += ["Where the simulator-trained trees put the real taps: `%s`" % json.dumps(rt["sim_zone_predictions"]), ""]

    # ---------------------------------------------------------------- simulated
    L += ["## 2. Eleven zones (simulated test set, %s impacts)" % ("8,800" if S else "?"), "",
          "Simulated by `simulate.py`, calibrated to the real taps (fit loss %.2f -> %.2f). Not yet checked against "
          "real zone labels." % (sim.get("_fit", {}).get("start", float("nan")), sim.get("_fit", {}).get("final", float("nan"))), "",
          "| Model | Inputs | 11 zones | top/mid/bottom | left/centre/right |", "|---|---|---|---|---|"]
    F = S.get("features", {})
    for k, m, inp in (("old4", "Boosted trees", "4 old firmware features"), ("piezo", "Boosted trees", "17 new piezo features"),
                      ("piezo_imu", "Boosted trees", "piezo + post-impact IMU")):
        if k in F:
            L.append("| %s | %s | %s | %s | %s |" % (m, inp, pct(F[k]["test_acc_11zones"]), pct(F[k]["row_acc"]), pct(F[k]["col_acc"])))
    for k, inp in (("mlp_piezo", "piezo features + spectrum + waveform"), ("mlp_piezo_imu", "same + IMU")):
        m = S.get("mlp", {}).get(k)
        if m:
            L.append("| MLP (%d epochs) | %s | %s | %s | %s |" % (m["epochs"], inp, pct(m["test_acc_11zones"]), pct(m["row_acc"]), pct(m["col_acc"])))
    for k, inp in (("piezo", "raw waveform + piezo features"), ("piezo_imu", "raw waveform + piezo + IMU")):
        m = cnn.get(k)
        if m and "test" in m:
            L.append("| NumPy CNN (%d epochs, %d params) | %s | %s | %s | %s |" % (
                m["epochs"], m["parameters"], inp, pct(m["test"]["acc"]), pct(m["test"]["row_acc"]), pct(m["test"]["col_acc"])))
    for k, inp in (("piezo", "piezo"), ("piezo_imu", "piezo + IMU")):
        m = S.get("tree", {}).get(k)
        if m:
            L.append("| ESP32 tree (depth %d) | %s | %s | | |" % (m["depth"], inp, pct(m["test_acc_11zones"])))
    L.append("")
    loc = S.get("location", {})
    if loc:
        L += ["Hit-point error (median): piezo only %.1f cm (across %.1f, along %.1f); piezo + IMU %.1f cm." % (
            loc["piezo"]["median_err_cm"], loc["piezo"]["median_abs_err_across_cm"], loc["piezo"]["median_abs_err_along_cm"],
            loc["piezo_imu"]["median_err_cm"]), ""]
    for k in ("piezo", "piezo_imu"):
        m = cnn.get(k)
        if m and "test" in m:
            L.append("NumPy CNN %s hit-point error (median): %.1f cm." % (k.replace("_", " + "), m["test"]["loc_median_err_cm"]))
    lc = S.get("learning_curve")
    if lc:
        L += ["", "### Examples per zone vs accuracy (boosted trees)", "",
              "| per zone | " + " | ".join(map(str, lc["n_per_zone"])) + " |",
              "|---|" + "---|" * len(lc["n_per_zone"]),
              "| piezo | " + " | ".join(pct(x) for x in lc["piezo"]) + " |",
              "| piezo + IMU | " + " | ".join(pct(x) for x in lc["piezo_imu"]) + " |", ""]

    # ---------------------------------------------------------------- figures
    figs = [("zone/sim_vs_real.png", "real taps vs calibrated simulator"),
            ("zone/racket_accuracy_map.png", "accuracy at every point of the face"),
            ("zone/confusion_zones.png", "MLP confusion matrices"),
            ("zone/training_curves.png", "MLP loss/accuracy per epoch"),
            ("zone/learning_curve.png", "accuracy vs examples per zone"),
            ("zone/real_taps_check.png", "real-tap check"),
            ("zone_cnn_piezo/curves.png", "CNN loss/accuracy per epoch"),
            ("zone_cnn_piezo/confusion.png", "CNN confusion (piezo)"),
            ("zone_cnn_piezo_imu/confusion.png", "CNN confusion (piezo + IMU)")]
    L += ["", "## 3. Figures", ""]
    for p, d in figs:
        if os.path.exists(os.path.join(R, p)):
            L.append("- [%s](%s): %s" % (p, p, d))
    try:
        real = load_real(a.data)
        L += ["", "Real data used: %d taps (%s)." % (len(real["label"]), ", ".join(
            "%s %d" % (k, v) for k, v in zip(*np.unique(real["label"], return_counts=True))))]
    except Exception:
        pass
    out = os.path.join(R, "SUMMARY.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nwrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--data", default="../../data/labeled")
    main(ap.parse_args())
