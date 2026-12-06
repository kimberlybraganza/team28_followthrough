"""Finite-difference gradient check for cnn_numpy (run: python tests/test_cnn_numpy.py from ml/zone).
Every layer's analytic gradient must match the numerical one."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cnn_numpy as cn  # noqa: E402


def total_loss(net, wave, tab, y, uv, mask, sweet, zone, mode):
    logits, loc = net.forward(wave, tab)
    if mode == "sim":
        l1, g1 = cn.zone_loss(logits, y)
        l2, g2 = cn.loc_loss(loc, uv, mask)
        return l1 + 0.5 * l2, g1, 0.5 * g2
    l1, g1 = cn.partial_loss(logits, sweet, zone, center=4)
    return l1, g1, np.zeros_like(loc)


def check(mode, seed=0, n_checks=6, eps=1e-6):
    cn.DT = np.float64
    rng = np.random.default_rng(seed)
    net = cn.ZoneCNN(n_tab=5, seed=seed)
    B, L = 4, 64
    wave = rng.normal(0, 1, (B, 2, L))
    tab = rng.normal(0, 1, (B, 5))
    y = rng.integers(0, 11, B)
    uv = rng.normal(0, 1, (B, 2))
    mask = np.array([1.0, 0.0, 1.0, 1.0])
    sweet = np.array([1, 0, 0, 1])
    zone = np.array([-1, -1, 7, -1])
    args = (wave, tab, y, uv, mask, sweet, zone, mode)
    loss, gl, gc = total_loss(net, *args)
    net.backward(gl, gc)
    worst = 0.0
    for li, layer in enumerate(net.layers()):
        for name, w, g, _ in layer.params():
            g = g.copy()
            for _ in range(n_checks):
                i = tuple(rng.integers(0, s) for s in w.shape)
                old = w[i]
                w[i] = old + eps
                lp = total_loss(net, *args)[0]
                w[i] = old - eps
                lm = total_loss(net, *args)[0]
                w[i] = old
                num = (lp - lm) / (2 * eps)
                rel = abs(num - g[i]) / max(1e-7, abs(num) + abs(g[i]))
                worst = max(worst, rel if abs(num) + abs(g[i]) > 1e-9 else 0.0)
    return worst


if __name__ == "__main__":
    ok = True
    for mode in ("sim", "real"):
        w = check(mode)
        print("gradient check (%s loss): worst relative error %.2e" % (mode, w))
        ok &= w < 1e-4
    print("GRADIENTS OK" if ok else "GRADIENT MISMATCH")
    sys.exit(0 if ok else 1)
