"""Train impact-zone models (CPU only, scikit-learn) and check them on your real taps.

    python train_sklearn.py --synth ../../data/synth --data ../../data/labeled --out ../results/zone

Runs in ~10 min on a laptop or a small VM. What it does:
  1. features   gradient-boosted trees on: the 4 old firmware features / 17 new piezo features /
                piezo + post-impact IMU features (IMU needs the firmware patch)
  2. MLP        a neural network trained epoch by epoch on piezo features + log spectrum + the
                first 32 ms of the waveform, with and without IMU; loss/accuracy logged per epoch
  3. curve      accuracy vs how many examples per zone you train on (why augmentation matters)
  4. location   regression of the (u, v) hit point -> average error in cm
  5. map        accuracy at every point of the racket face (the 'map of the whole string bed')
  6. real       the honest check: models trained ONLY on the simulator (calibrated on half A of
                your real taps) predict sweet/mishit for the other half B, and vice versa
  7. on-device  a depth-8 decision tree small enough for the ESP32 (export_zone_model.py)
Writes metrics.json, training_log.csv, models_zone.pkl and figures to --out.
"""
import argparse
import copy
import csv
import json
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import simulate as sim
from augment import augment, augment_batch
from calibrate import split_fold
from common import FRAME_R, Z, ZONES, load_real, zone_of
from zfeatures import IMU_NAMES, PIEZO_NAMES, batch_piezo, log_spectrum, wave_small

# chart styling (reference palette: categorical slots 1-2, text inks, recessive grid)
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9.5})
SHORT = ["TL", "TC", "TR", "ML", "C", "MR", "BL", "BC", "BR", "frame", "miss"]
CLASSES = np.arange(len(ZONES))


# ---------------------------------------------------------------- features
def old4(piezo):
    """The 4 features the current firmware uses (same math as ml/src/features.py)."""
    x = np.asarray(piezo, float)
    n = x.shape[1]
    spec = np.abs(np.fft.fft(x, axis=1))[:, : n // 2] ** 2
    freqs = np.arange(n // 2) * 2000 / n
    total = spec.sum(1)
    total[total == 0] = 1
    cols = [spec[:, (freqs >= lo) & (freqs < hi)].sum(1) / total for lo, hi in ((50, 150), (150, 300), (300, 600))]
    peak = np.abs(x).max(1)
    peak[peak == 0] = 1
    over = np.abs(x) > 0.2 * peak[:, None]
    last = n - 1 - np.argmax(over[:, ::-1], axis=1)
    cols.append(last * 1000 / 2000)
    return np.stack(cols, 1)


def feats(d, which):
    p = d["piezo"]
    if which == "old4":
        return old4(p)
    zf = batch_piezo(p)
    if which == "piezo":
        return zf
    if which == "piezo_imu":
        return np.hstack([zf, d["imu"]])
    deep = np.hstack([zf, log_spectrum(p), wave_small(p)])
    if which == "mlp":
        return deep
    if which == "mlp_imu":
        return np.hstack([deep, d["imu"]])
    raise ValueError(which)


def load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def cat(*ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def take(d, idx):
    return {k: v[idx] for k, v in d.items()}


def per_zone(d, n, rng):
    idx = np.concatenate([rng.permutation(np.nonzero(d["zone"] == z)[0])[:n] for z in CLASSES])
    return take(d, idx)


def row_col_acc(y, p):
    s = y < 9
    ps = np.where(p < 9, p, -10)
    return float(np.mean((ps[s] // 3) == (y[s] // 3))), float(np.mean((ps[s] % 3) == (y[s] % 3)))


def hgb(seed=0):
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, early_stopping=True,
                                          validation_fraction=0.1, random_state=seed)


# ---------------------------------------------------------------- MLP with per-epoch logging
def train_mlp(Xtr, ytr, Xva, yva, epochs, tag, log_rows, hidden=(256, 128), seed=0, verbose=True, regen=None):
    """regen: optional function(rng) -> fresh training features for every epoch (online augmentation)."""
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-3, batch_size=256, learning_rate_init=1e-3,
                        random_state=seed)
    rng = np.random.default_rng(seed)
    sub = rng.permutation(len(A))[:6000]
    best, best_acc, hist = None, -1, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        if regen is not None and ep > 1:
            A = sc.transform(regen(rng))
        perm = rng.permutation(len(A))
        clf.partial_fit(A[perm], ytr[perm], classes=CLASSES)
        ptr = clf.predict_proba(A[sub])
        pva = clf.predict_proba(B)
        row = {"model": tag, "epoch": ep,
               "train_loss": log_loss(ytr[sub], ptr, labels=CLASSES),
               "train_acc": float(np.mean(ptr.argmax(1) == ytr[sub])),
               "val_loss": log_loss(yva, pva, labels=CLASSES),
               "val_acc": float(np.mean(pva.argmax(1) == yva)), "sec": round(time.time() - t0, 1)}
        hist.append(row)
        log_rows.append(row)
        if verbose:
            print("  [%s] epoch %3d  train_loss %.3f  val_loss %.3f  train_acc %.3f  val_acc %.3f  (%.0fs)" %
                  (tag, ep, row["train_loss"], row["val_loss"], row["train_acc"], row["val_acc"], row["sec"]))
        if row["val_acc"] > best_acc:
            best_acc, best = row["val_acc"], copy.deepcopy(clf)
    return best, sc, hist


# ---------------------------------------------------------------- racket drawing helpers
def draw_face(ax, labels=False):
    ax.add_patch(Ellipse((0, 0), 2, 2, fill=False, ec=INK, lw=1.2))
    ax.add_patch(Ellipse((0, 0), 2 * FRAME_R, 2 * FRAME_R, fill=False, ec=INK, lw=1.2))
    for c in (-1 / 3, 1 / 3):
        h = np.sqrt(1 - c * c)
        ax.plot([c, c], [-h, h], color=INK, lw=0.6, ls=":")
        ax.plot([-h, h], [c, c], color=INK, lw=0.6, ls=":")
    if labels:
        for i, (uu, vv) in enumerate([(-0.62, 0.62), (0, 0.66), (0.62, 0.62), (-0.66, 0), (0, 0), (0.66, 0),
                                      (-0.62, -0.62), (0, -0.66), (0.62, -0.62)]):
            ax.text(uu, vv, SHORT[i], ha="center", va="center", fontsize=10, color=INK)
        ax.text(0, 1.075, "frame", ha="center", va="center", fontsize=8, color=INK)
        ax.annotate("throat / handle\n(piezo + IMU)", (0, -1.15), (0, -1.45), ha="center", fontsize=8,
                    color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.55, 1.3)
    ax.set_aspect(1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def face_grid(step):
    g = np.arange(-FRAME_R, FRAME_R + 1e-9, step)
    U, V = np.meshgrid(g, g)
    m = np.sqrt(U ** 2 + V ** 2) <= FRAME_R - 0.01
    return g, U, V, m


def accuracy_map(models, prm, step, per_cell, seed=7):
    """Simulate `per_cell` impacts at every grid point; accuracy of each model per point."""
    g, U, V, m = face_grid(step)
    u = np.repeat(U[m], per_cell)
    v = np.repeat(V[m], per_cell)
    rng = np.random.default_rng(seed)
    kind = (rng.random(len(u)) < 0.5).astype(int)
    out = {}
    win, ok, imu = sim.simulate_points(u, v, kind, prm, rng, with_imu=True)
    d = {"piezo": win, "imu": imu}
    truth = zone_of(u, v)
    cell = np.repeat(np.arange(m.sum()), per_cell)
    for name, (model, sc, which) in models.items():
        X = feats(d, which)
        if sc is not None:
            X = sc.transform(X)
        pred = model.predict(X)
        right = (pred == truth) & ok
        acc = np.bincount(cell, right, minlength=m.sum()) / np.maximum(np.bincount(cell, ok, minlength=m.sum()), 1)
        A = np.full(U.shape, np.nan)
        A[m] = acc
        out[name] = A
    trig = np.full(U.shape, np.nan)
    trig[m] = np.bincount(cell, ok, minlength=m.sum()) / per_cell
    return g, out, trig


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


# ---------------------------------------------------------------- main
def main(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    M = {}           # metrics
    models = {}
    log_rows = []
    T0 = time.time()

    tr = cat(load_npz(os.path.join(a.synth, "train.npz")))
    va = load_npz(os.path.join(a.synth, "val.npz"))
    te = load_npz(os.path.join(a.synth, "test.npz"))
    print("synthetic: train %d, val %d, test %d events, %d zones" % (len(tr["zone"]), len(va["zone"]),
                                                                     len(te["zone"]), len(ZONES)))
    ytr, yva, yte = tr["zone"], va["zone"], te["zone"]

    # 1. feature sets with gradient-boosted trees ------------------------------------------
    print("\n[1] gradient-boosted trees on three feature sets")
    M["features"] = {}
    for which in ("old4", "piezo", "piezo_imu"):
        t = time.time()
        clf = hgb().fit(feats(tr, which), ytr)
        p = clf.predict(feats(te, which))
        acc = float(np.mean(p == yte))
        r, c = row_col_acc(yte, p)
        M["features"][which] = {"test_acc_11zones": acc, "row_acc": r, "col_acc": c,
                                "per_zone": {ZONES[z]: float(np.mean(p[yte == z] == z)) for z in CLASSES},
                                "taps_acc": float(np.mean(p[te["kind"] == 0] == yte[te["kind"] == 0])),
                                "hits_acc": float(np.mean(p[te["kind"] == 1] == yte[te["kind"] == 1])),
                                "n_features": int(feats(take(te, slice(0, 1)), which).shape[1])}
        models["hgb_" + which] = (clf, None, which)
        print("  %-10s 11-zone acc %.3f | top/mid/bottom %.3f | left/centre/right %.3f  (%.0fs)" %
              (which, acc, r, c, time.time() - t))

    # 2. neural network, epoch by epoch ------------------------------------------------------
    print("\n[2] MLP neural network (per-epoch log)")
    M["mlp"] = {}
    for which, tag in (("mlp", "mlp_piezo"), ("mlp_imu", "mlp_piezo_imu")):
        Xtr, Xva, Xte = feats(tr, which), feats(va, which), feats(te, which)
        regen = None
        if a.online_aug:
            def regen(r, which=which):
                return feats({"piezo": augment_batch(tr["piezo"], r), "imu": tr["imu"]}, which)
        clf, sc, hist = train_mlp(Xtr, ytr, Xva, yva, a.epochs, tag, log_rows, regen=regen)
        p = clf.predict(sc.transform(Xte))
        acc = float(np.mean(p == yte))
        r, c = row_col_acc(yte, p)
        cm = confusion_matrix(yte, p, labels=CLASSES)
        M["mlp"][tag] = {"test_acc_11zones": acc, "row_acc": r, "col_acc": c, "n_inputs": int(Xtr.shape[1]),
                         "best_val_acc": max(h["val_acc"] for h in hist), "epochs": a.epochs,
                         "per_zone": {ZONES[z]: float(cm[z, z] / max(cm[z].sum(), 1)) for z in CLASSES},
                         "confusion": cm.tolist()}
        models[tag] = (clf, sc, which)
        print("  %s: TEST acc %.3f | rows %.3f | columns %.3f" % (tag, acc, r, c))
    with open(os.path.join(a.out, "training_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    # 3. learning curve ----------------------------------------------------------------------
    print("\n[3] accuracy vs examples per zone")
    M["learning_curve"] = {"n_per_zone": [], "piezo": [], "piezo_imu": []}
    for n in a.curve:
        sub = per_zone(tr, n, rng)
        M["learning_curve"]["n_per_zone"].append(n)
        for which in ("piezo", "piezo_imu"):
            clf = hgb().fit(feats(sub, which), sub["zone"]) if n >= 30 else \
                HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(feats(sub, which), sub["zone"])
            acc = float(np.mean(clf.predict(feats(te, which)) == yte))
            M["learning_curve"][which].append(acc)
        print("  %5d per zone: piezo %.3f   piezo+imu %.3f" % (n, M["learning_curve"]["piezo"][-1],
                                                              M["learning_curve"]["piezo_imu"][-1]))

    # 4. where exactly? regression of the hit point -------------------------------------------
    print("\n[4] hit-point regression (face hits only)")
    M["location"] = {}
    face_tr = tr["zone"] != Z["miss"]
    face_te = te["zone"] != Z["miss"]
    for which in ("piezo", "piezo_imu"):
        Xtr, Xte = feats(take(tr, face_tr), which), feats(take(te, face_te), which)
        ru = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=0).fit(Xtr, tr["u"][face_tr])
        rv = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=0).fit(Xtr, tr["v"][face_tr])
        du = (ru.predict(Xte) - te["u"][face_te]) * sim.DEFAULT["half_width_m"] * 100
        dv = (rv.predict(Xte) - te["v"][face_te]) * sim.DEFAULT["half_length_m"] * 100
        err = np.sqrt(du ** 2 + dv ** 2)
        M["location"][which] = {"median_err_cm": float(np.median(err)), "mean_err_cm": float(err.mean()),
                                "median_abs_err_across_cm": float(np.median(np.abs(du))),
                                "median_abs_err_along_cm": float(np.median(np.abs(dv)))}
        models["loc_u_" + which] = (ru, None, which)
        models["loc_v_" + which] = (rv, None, which)
        print("  %-10s median error %.1f cm (across %.1f, along %.1f)" % (
            which, np.median(err), np.median(np.abs(du)), np.median(np.abs(dv))))

    # 5. on-device decision trees -------------------------------------------------------------
    print("\n[5] ESP32-size decision trees")
    M["tree"] = {}
    for which in ("piezo", "piezo_imu"):
        clf = DecisionTreeClassifier(max_depth=a.tree_depth, min_samples_leaf=20, random_state=0)
        clf.fit(feats(tr, which), ytr)
        acc = float(np.mean(clf.predict(feats(te, which)) == yte))
        M["tree"][which] = {"test_acc_11zones": acc, "depth": a.tree_depth, "leaves": int(clf.get_n_leaves())}
        models["tree_" + which] = (clf, None, which)
        print("  depth-%d tree on %-10s acc %.3f (%d leaves)" % (a.tree_depth, which, acc, clf.get_n_leaves()))

    # 6. the honest check on real taps --------------------------------------------------------
    if a.data and os.path.isdir(a.data) and a.synth_folds:
        print("\n[6] real taps: trained on simulator calibrated with the OTHER half of the taps")
        real = load_real(a.data)
        y_real = (real["label"] == "sweet").astype(int)
        names = ["real_only_tree_old4", "real_only_aug_hgb", "sim_only_hgb", "sim_only_mlp", "sim_plus_aug_real"]
        pred = {k: np.full(len(y_real), -1) for k in names}
        zone_pred = np.full(len(y_real), -1)
        for train_f, test_f in (("A", "B"), ("B", "A")):
            trm = split_fold(real, train_f)
            tem = split_fold(real, test_f)
            Rtr = {"piezo": real["piezo"][trm]}
            Rte = {"piezo": real["piezo"][tem]}
            # (a) what you have today: depth-4 tree on the 4 old features, real labels only
            t4 = DecisionTreeClassifier(max_depth=4, random_state=0).fit(old4(Rtr["piezo"]), y_real[trm])
            pred["real_only_tree_old4"][tem] = t4.predict(old4(Rte["piezo"]))
            # (b) real labels only, but augmented x40 and the new features
            ax_, ay_ = augment(Rtr["piezo"], y_real[trm], 40, np.random.default_rng(1))
            hb = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(batch_piezo(ax_), ay_)
            pred["real_only_aug_hgb"][tem] = hb.predict(batch_piezo(Rte["piezo"]))
            # (c) simulator only (zero real labels used for training)
            S = cat(load_npz(os.path.join(a.synth_folds + train_f, "train.npz")),
                    load_npz(os.path.join(a.synth_folds + train_f, "val.npz")))
            S = take(S, np.random.default_rng(2).permutation(len(S["zone"])))
            sh = hgb().fit(feats(S, "piezo"), S["zone"])
            zp = sh.predict(feats(Rte, "piezo"))
            zone_pred[tem] = zp
            pred["sim_only_hgb"][tem] = (zp == Z["center"]).astype(int)
            nh = min(6000, len(S["zone"]) // 5)          # hold out a slice for picking the best epoch
            sv = {k: v[-nh:] for k, v in S.items()}
            mlp, sc, _ = train_mlp(feats(S, "mlp")[:-nh], S["zone"][:-nh], feats(sv, "mlp"), sv["zone"],
                                   max(10, a.epochs // 2), "fold" + train_f, [], verbose=False)
            pred["sim_only_mlp"][tem] = (mlp.predict(sc.transform(feats(Rte, "mlp"))) == Z["center"]).astype(int)
            # (d) simulator + augmented real taps, binary sweet-vs-not
            Xs = feats(S, "piezo")
            ys = (S["zone"] == Z["center"]).astype(int)
            Xr = batch_piezo(ax_)
            wr = np.full(len(Xr), 0.5 * len(Xs) / len(Xr))
            comb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(
                np.vstack([Xs, Xr]), np.concatenate([ys, ay_]), sample_weight=np.concatenate([np.ones(len(Xs)), wr]))
            pred["sim_plus_aug_real"][tem] = comb.predict(batch_piezo(Rte["piezo"]))
        M["real_taps"] = {"n": int(len(y_real)), "n_sweet": int(y_real.sum()), "split": "2-fold, A/B alternate taps"}
        for k in names:
            ok = int(np.sum(pred[k] == y_real))
            lo, hi = wilson(ok, len(y_real))
            M["real_taps"][k] = {"acc": ok / len(y_real), "ci95": [lo, hi],
                                 "sweet_recall": float(np.mean(pred[k][y_real == 1] == 1)),
                                 "mishit_recall": float(np.mean(pred[k][y_real == 0] == 0))}
            print("  %-22s %2d/%d = %.2f  (95%% CI %.2f-%.2f)" % (k, ok, len(y_real), ok / len(y_real), lo, hi))
        M["real_taps"]["sim_zone_predictions"] = {
            lab: {ZONES[z]: int(np.sum((zone_pred == z) & (real["label"] == lab))) for z in CLASSES
                  if np.sum((zone_pred == z) & (real["label"] == lab))}
            for lab in ("sweet", "mishit")}
        print("  where the simulator-trained model puts real taps:", M["real_taps"]["sim_zone_predictions"])

    # 7. accuracy over the whole face -----------------------------------------------------------
    print("\n[7] accuracy map over the racket face")
    prm = sim.load_params()
    g, maps, trig = accuracy_map({"piezo only (today's hardware)": models["hgb_piezo"],
                                  "piezo + post-impact IMU (firmware patch)": models["hgb_piezo_imu"]},
                                 prm, a.map_step, a.map_per_cell)
    M["map"] = {k: float(np.nanmean(v)) for k, v in maps.items()}
    M["map"]["trigger_rate"] = float(np.nanmean(trig))
    np.savez_compressed(os.path.join(a.out, "accuracy_map.npz"), grid=g, trigger=trig,
                        **{k.split(" ")[0] + ("_imu" if "IMU" in k else ""): v for k, v in maps.items()})

    with open(os.path.join(a.out, "models_zone.pkl"), "wb") as f:
        pickle.dump({"models": models, "zones": ZONES, "piezo_features": PIEZO_NAMES, "imu_features": IMU_NAMES}, f)
    M["minutes"] = round((time.time() - T0) / 60, 1)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(M, f, indent=2)
    figures(M, log_rows, g, maps, trig, a.out)
    print("\ndone in %.1f min -> %s" % (M["minutes"], a.out))


def figures(M, log_rows, g, maps, trig, out):
    # training curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for tag, col, lab in (("mlp_piezo", BLUE, "piezo only"), ("mlp_piezo_imu", ORANGE, "piezo + IMU")):
        h = [r for r in log_rows if r["model"] == tag]
        if not h:
            continue
        e = [r["epoch"] for r in h]
        ax[0].plot(e, [r["train_loss"] for r in h], color=col, lw=2, ls="--", label=lab + ", train")
        ax[0].plot(e, [r["val_loss"] for r in h], color=col, lw=2, label=lab + ", validation")
        ax[1].plot(e, [r["train_acc"] for r in h], color=col, lw=2, ls="--", label=lab + ", train")
        ax[1].plot(e, [r["val_acc"] for r in h], color=col, lw=2, label=lab + ", validation")
    ax[0].set_title("MLP training: cross-entropy loss per epoch")
    ax[1].set_title("MLP training: 11-zone accuracy per epoch")
    for a_ in ax:
        a_.set_xlabel("epoch")
        a_.grid(True)
        a_.legend(frameon=False, fontsize=8)
    ax[1].set_ylim(0, 1)
    fig.text(0.01, 0.01, "Trained and validated on simulated impacts (calibrated to real taps).", color=MUTED, fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(os.path.join(out, "training_curves.png"), dpi=130)
    plt.close()

    # confusion matrices
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.8))
    for a_, tag, title in ((ax[0], "mlp_piezo", "piezo only"), (ax[1], "mlp_piezo_imu", "piezo + post-impact IMU")):
        cm = np.asarray(M["mlp"][tag]["confusion"], float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        a_.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(ZONES)):
            for j in range(len(ZONES)):
                if cm[i, j] >= 0.05:
                    a_.text(j, i, "%d" % round(100 * cm[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.55 else INK)
        a_.set_xticks(range(len(ZONES)), SHORT, fontsize=8)
        a_.set_yticks(range(len(ZONES)), SHORT, fontsize=8)
        a_.set_xlabel("predicted zone")
        a_.set_ylabel("true zone")
        a_.set_title("%s: %.0f%% of simulated test impacts correct" % (title, 100 * M["mlp"][tag]["test_acc_11zones"]))
    fig.text(0.01, 0.01, "Row-normalised %. TL = top-left ... BR = bottom-right. Simulated test set.", color=MUTED, fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(os.path.join(out, "confusion_zones.png"), dpi=130)
    plt.close()

    # racket maps
    fig, ax = plt.subplots(1, 3, figsize=(14, 5.4))
    draw_face(ax[0], labels=True)
    ax[0].set_title("The 11 classes")
    ax[0].text(0, 1.22, "miss = triggered, but not a ball on the face", ha="center", fontsize=8, color=MUTED)
    ext = (g[0], g[-1], g[0], g[-1])
    for a_, (name, A) in zip(ax[1:], maps.items()):
        im = a_.imshow(A, origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=1)
        draw_face(a_)
        a_.set_title("%s\nmean accuracy %.0f%%" % (name, 100 * np.nanmean(A)))
    cb = fig.colorbar(im, ax=ax[1:], fraction=0.025, pad=0.02)
    cb.set_label("share of impacts at that point classified into the right zone")
    fig.text(0.01, 0.01, "Simulated impacts at every point (half gentle taps, half full hits). "
             "Accuracy dips on zone borders by design.", color=MUTED, fontsize=8)
    plt.savefig(os.path.join(out, "racket_accuracy_map.png"), dpi=130, bbox_inches="tight")
    plt.close()

    # learning curve
    lc = M["learning_curve"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(lc["n_per_zone"], lc["piezo"], "-o", color=BLUE, lw=2, ms=8, label="piezo only")
    ax.plot(lc["n_per_zone"], lc["piezo_imu"], "-o", color=ORANGE, lw=2, ms=8, label="piezo + IMU")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.axvline(20, color=MUTED, lw=1, ls=":")
    ax.text(21, 0.05, "~what one afternoon of\nreal taps gives you", color=MUTED, fontsize=8)
    ax.set_xlabel("training examples per zone (log scale)")
    ax.set_ylabel("11-zone test accuracy")
    ax.set_title("More examples per zone -> better zone accuracy")
    ax.grid(True)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "learning_curve.png"), dpi=130)
    plt.close()

    # real taps
    if "real_taps" in M:
        R = M["real_taps"]
        keys = [("real_only_tree_old4", "Today: depth-4 tree,\n4 old features, real labels"),
                ("real_only_aug_hgb", "Real labels x40\naugmented, new features"),
                ("sim_only_hgb", "Simulator only\n(boosted trees)"),
                ("sim_only_mlp", "Simulator only\n(MLP)"),
                ("sim_plus_aug_real", "Simulator +\naugmented real")]
        fig, ax = plt.subplots(figsize=(10, 4.3))
        x = np.arange(len(keys))
        acc = [R[k]["acc"] for k, _ in keys]
        lo = [R[k]["acc"] - R[k]["ci95"][0] for k, _ in keys]
        hi = [R[k]["ci95"][1] - R[k]["acc"] for k, _ in keys]
        ax.bar(x, acc, width=0.55, color=BLUE, edgecolor="white", linewidth=2)
        ax.errorbar(x, acc, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=4, lw=1)
        for i, v in enumerate(acc):
            ax.text(i, 0.04, "%.0f%%" % (100 * v), ha="center", color="white", fontsize=10)
        ax.set_xticks(x, [k[1] for k in keys], fontsize=8)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color=MUTED, lw=1, ls=":")
        ax.set_ylabel("accuracy on held-out real taps")
        ax.set_title("Sweet vs mishit on your %d real taps (2-fold, never trained on the test half); bars = 95%% CI"
                     % R["n"])
        ax.grid(True, axis="y")
        plt.tight_layout()
        plt.savefig(os.path.join(out, "real_taps_check.png"), dpi=130)
        plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="../../data/synth")
    ap.add_argument("--synth_folds", default="../../data/synth_fold",
                    help="prefix of the per-fold sets made with sim_params_foldA/B.json ('' to skip)")
    ap.add_argument("--data", default="../../data/labeled")
    ap.add_argument("--out", default="../results/zone")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--online_aug", type=int, default=1, help="1 = fresh augmentation of the training set every epoch")
    ap.add_argument("--tree_depth", type=int, default=8)
    ap.add_argument("--curve", type=int, nargs="+", default=[20, 50, 100, 300, 1000, 3000])
    ap.add_argument("--map_step", type=float, default=0.05)
    ap.add_argument("--map_per_cell", type=int, default=10)
    main(ap.parse_args())
