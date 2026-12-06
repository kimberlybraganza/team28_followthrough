"""Check that the ESP32 code computes the same features and the same predictions as Python.

    python check_zone_parity.py --data ../../data/labeled --synth ../../data/synth --firmware ../../firmware

Runs firmware/zone_features.py and firmware/zone_model.py under normal Python (the pure-Python
FFT path, same as a board without ulab) on your real taps + simulated events, and compares
with ml/zone/zfeatures.py. Prints the largest difference; anything below ~1e-6 is a match.
"""
import argparse
import importlib.util
import os

import numpy as np

from common import load_real
from zfeatures import IMU_NAMES, PIEZO_NAMES, batch_piezo


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data/labeled")
    ap.add_argument("--synth", default="../../data/synth")
    ap.add_argument("--firmware", default="../../firmware")
    ap.add_argument("--n_synth", type=int, default=300)
    a = ap.parse_args()
    zf = load_module(os.path.join(a.firmware, "zone_features.py"), "zone_features_fw")
    assert list(zf.PIEZO_NAMES) == list(PIEZO_NAMES), "feature names differ"
    assert list(zf.IMU_NAMES) == list(IMU_NAMES), "IMU feature names differ"
    windows = []
    imu = []
    if os.path.isdir(a.data):
        r = load_real(a.data)
        windows += [list(map(int, w)) for w in r["piezo"]]
        imu += [None] * len(r["piezo"])
    with np.load(os.path.join(a.synth, "test.npz")) as d:
        idx = np.random.default_rng(0).permutation(len(d["zone"]))[: a.n_synth]
        windows += [list(map(int, w)) for w in d["piezo"][idx]]
        imu += list(d["imu"][idx])
    ref = batch_piezo(np.asarray(windows))
    fw = np.array([[zf.piezo_zone_features(w)[k] for k in PIEZO_NAMES] for w in windows])
    diff = np.abs(fw - ref)
    rel = diff / (np.abs(ref) + 1e-3)
    worst = np.unravel_index(np.argmax(rel), rel.shape)
    print("features: %d windows x %d features, max abs diff %.2e, max rel diff %.2e (%s)" % (
        len(windows), len(PIEZO_NAMES), diff.max(), rel.max(), PIEZO_NAMES[worst[1]]))
    mp = os.path.join(a.firmware, "zone_model.py")
    if os.path.exists(mp):
        zm = load_module(mp, "zone_model_fw")
        agree = []
        for i, w in enumerate(windows):
            f_np = dict(zip(PIEZO_NAMES, map(float, ref[i])))
            f_fw = zf.piezo_zone_features(w)
            for fn in ("classify_contact_v2", "classify_zone_piezo"):
                if hasattr(zm, fn):
                    agree.append(getattr(zm, fn)(f_np)[0] == getattr(zm, fn)(f_fw)[0])
            if imu[i] is not None and hasattr(zm, "classify_zone"):
                f_np.update(dict(zip(IMU_NAMES, map(float, imu[i]))))
                f_fw.update(dict(zip(IMU_NAMES, map(float, imu[i]))))
                agree.append(zm.classify_zone(f_np)[0] == zm.classify_zone(f_fw)[0])
        print("model outputs from firmware features vs Python features: %d/%d agree" % (sum(agree), len(agree)))
    ok = rel.max() < 1e-4
    print("PARITY OK" if ok else "PARITY MISMATCH - check the feature that differs")
