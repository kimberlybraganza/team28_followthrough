"""Generate the synthetic impact-zone dataset (train / val / test .npz files).

    python make_dataset.py --out ../../data/synth --train 3000 --val 400 --test 800
    python make_dataset.py --out ../../data/synth_foldA --params sim_params_foldA.json   # for the honest real-tap check

Sizes are per zone (11 zones). 3000/zone = 33k training events, ~1 min on a laptop.
On a bigger VM use e.g. --train 20000 for the CNN.
Each file holds: piezo (n,256) int16, imu (n,13), zone, coarse, u, v, kind (0 tap / 1 hit), J.
"""
import argparse
import os
import time

import numpy as np

import simulate as sim


def make(out, n_train, n_val, n_test, params_path, seed, p_hit):
    os.makedirs(out, exist_ok=True)
    prm = sim.load_params(params_path)
    for name, n, s in (("train", n_train, seed), ("val", n_val, seed + 1), ("test", n_test, seed + 2)):
        if n <= 0:
            continue
        t0 = time.time()
        rng = np.random.default_rng(s)
        parts = []
        left = n
        while left > 0:                       # chunks keep memory small for big sets
            k = min(left, 1500)
            parts.append(sim.simulate(k, prm, rng, kind_p_hit=p_hit))
            left -= k
        d = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        path = os.path.join(out, "%s.npz" % name)
        np.savez_compressed(path, **d)
        print("%-5s %6d events -> %s (%.0fs)" % (name, len(d["zone"]), path, time.time() - t0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../data/synth")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--test", type=int, default=800)
    ap.add_argument("--params", default=sim.PARAMS_PATH, help="calibrated simulator parameters")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--p_hit", type=float, default=0.5, help="share of full-swing hits vs gentle taps")
    a = ap.parse_args()
    make(a.out, a.train, a.val, a.test, a.params, a.seed, a.p_hit)
