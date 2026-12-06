"""Train the NumPy 1-D CNN (cnn_numpy.py) on simulated impacts, CPU only.

    python train_cnn.py --synth ../../data/synth --out ../results/zone_cnn_piezo --epochs 20
    python train_cnn.py --synth ../../data/synth --out ../results/zone_cnn_piezo_imu --epochs 20 --use_imu
    # honest real-tap check: simulator calibrated on half A, fine-tuned on half A's taps, tested on half B
    python train_cnn.py --synth ../../data/synth_foldA --out ../results/zone_cnn_foldA \
        --real ../../data/labeled --real_train_fold A

Two heads: zone (11 classes, cross-entropy with label smoothing) and the (u, v) hit point
(smooth-L1, face impacts only). Fresh augmentation of the training set every epoch.
Fine-tuning on real taps uses a partial-label loss: 'sweet' must be centre, 'mishit' anything
except centre; taps with a zone label (docs/zone_detection.md section 5) use plain cross-entropy.
Writes log.csv (every epoch), model.npz (best epoch), metrics.json, curves.png, confusion.png.
Speed: ~1 min per epoch for 88k events on a 2-core CPU; use --max_train to go faster.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

import cnn_numpy as cn
from augment import augment, augment_batch
from calibrate import split_fold
from common import Z, ZONES, load_real
from zfeatures import batch_piezo

CENTER, MISS = Z["center"], Z["miss"]
K = len(ZONES)


def load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def tab_raw(piezo, imu, use_imu, chunk=20000):
    t = np.concatenate([batch_piezo(piezo[i:i + chunk]) for i in range(0, len(piezo), chunk)])
    if use_imu:
        t = np.hstack([t, imu])
    return t.astype(np.float32)


def waves(piezo):
    x = piezo.astype(np.float32)
    pk = np.abs(x).max(1, keepdims=True)
    pk[pk == 0] = 1
    return np.stack([x / 2048.0, x / pk], 1).astype(np.float32)


def forward_all(net, W, T, bs=1024):
    L, U = [], []
    for i in range(0, len(W), bs):
        lo, loc = net.forward(W[i:i + bs], T[i:i + bs])
        L.append(lo)
        U.append(loc)
    return np.concatenate(L), np.concatenate(U)


def lr_at(step, total, base, warm):
    if step < warm:
        return base * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * t)))


def main(a):
    t_all = time.time()
    os.makedirs(a.out, exist_ok=True)
    tr = load_npz(os.path.join(a.synth, "train.npz"))
    va = load_npz(os.path.join(a.synth, "val.npz"))
    te_path = os.path.join(a.synth, "test.npz")
    te = load_npz(te_path) if os.path.exists(te_path) else None
    rng = np.random.default_rng(a.seed)
    if a.max_train and len(tr["zone"]) > a.max_train:
        idx = rng.permutation(len(tr["zone"]))[: a.max_train]
        tr = {k: v[idx] for k, v in tr.items()}
    T0 = tab_raw(tr["piezo"], tr["imu"], a.use_imu)
    mu, sd = T0.mean(0), T0.std(0) + 1e-6

    def prep(d):
        return waves(d["piezo"]), (tab_raw(d["piezo"], d["imu"], a.use_imu) - mu) / sd

    Wtr, Ttr = waves(tr["piezo"]), (T0 - mu) / sd
    Wva, Tva = prep(va)
    ytr, yva = tr["zone"], va["zone"]
    uvtr = np.stack([tr["u"], tr["v"]], 1).astype(np.float32)
    net = cn.ZoneCNN(Ttr.shape[1], K, seed=a.seed)
    opt = cn.Adam(net, lr=a.lr, wd=1e-4)
    n = len(ytr)
    steps_per = n // a.batch
    total = steps_per * a.epochs
    print("train %d / val %d / test %d | %d tab features | %d parameters | %d steps per epoch" % (
        n, len(yva), 0 if te is None else len(te["zone"]), Ttr.shape[1], net.n_params(), steps_per), flush=True)
    hist, best_acc, step = [], -1.0, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        if a.online_aug and ep > 1:
            aug = augment_batch(tr["piezo"], rng)
            Wtr = waves(aug)
            Ttr = (tab_raw(aug, tr["imu"], a.use_imu) - mu) / sd
        perm = rng.permutation(n)
        tot, correct = 0.0, 0
        for b in range(steps_per):
            i = perm[b * a.batch:(b + 1) * a.batch]
            logits, loc = net.forward(Wtr[i], Ttr[i])
            l1, g1 = cn.zone_loss(logits, ytr[i])
            l2, g2 = cn.loc_loss(loc, uvtr[i], (ytr[i] != MISS).astype(np.float32))
            net.backward(g1, a.lam * g2)
            opt.lr = lr_at(step, total, a.lr, steps_per)
            opt.step()
            step += 1
            tot += (l1 + a.lam * l2) * len(i)
            correct += int(np.sum(logits.argmax(1) == ytr[i]))
        lv, _ = forward_all(net, Wva, Tva)
        pv = cn.softmax(lv.astype(np.float64))
        row = {"epoch": ep, "train_loss": tot / (steps_per * a.batch), "train_acc": correct / (steps_per * a.batch),
               "val_loss": float(-np.mean(np.log(pv[np.arange(len(yva)), yva] + 1e-12))),
               "val_acc": float(np.mean(pv.argmax(1) == yva)), "lr": float(opt.lr),
               "sec": round(time.time() - t0, 1)}
        hist.append(row)
        print("epoch %3d  train_loss %.4f  train_acc %.3f  val_loss %.4f  val_acc %.3f  lr %.1e  %.0fs" % (
            ep, row["train_loss"], row["train_acc"], row["val_loss"], row["val_acc"], row["lr"], row["sec"]),
            flush=True)
        if row["val_acc"] > best_acc:
            best_acc = row["val_acc"]
            np.savez(os.path.join(a.out, "model.npz"), mu=mu, sd=sd, use_imu=a.use_imu, **net.state())
        with open(os.path.join(a.out, "log.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(hist)

    with np.load(os.path.join(a.out, "model.npz")) as st:
        net.load(st)
    M = {"best_val_acc": best_acc, "use_imu": a.use_imu, "n_train": int(n), "epochs": a.epochs,
         "parameters": int(net.n_params())}
    if te is not None:
        Wte, Tte = prep(te)
        lt, loc = forward_all(net, Wte, Tte)
        yte = te["zone"]
        pred = lt.argmax(1)
        cm = np.zeros((K, K), int)
        np.add.at(cm, (yte, pred), 1)
        face = yte != MISS
        err = np.sqrt(((loc[face, 0] - te["u"][face]) * 12.5) ** 2 + ((loc[face, 1] - te["v"][face]) * 16.0) ** 2)
        s = yte < 9
        ps = np.where(pred < 9, pred, -10)
        M["test"] = {"acc": float(np.mean(pred == yte)), "confusion": cm.tolist(),
                     "row_acc": float(np.mean(ps[s] // 3 == yte[s] // 3)),
                     "col_acc": float(np.mean(ps[s] % 3 == yte[s] % 3)),
                     "per_zone": {ZONES[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(K)},
                     "loc_median_err_cm": float(np.median(err))}
        print("TEST: 11-zone acc %.3f | rows %.3f | columns %.3f | hit point median error %.1f cm" % (
            M["test"]["acc"], M["test"]["row_acc"], M["test"]["col_acc"], np.median(err)), flush=True)
    if a.real and a.real_train_fold in ("A", "B"):
        if a.use_imu:
            print("real taps have no post-impact IMU yet; skipping the real-tap stage for an --use_imu model")
        else:
            M["real"] = finetune_and_test(net, a, mu, sd, tr, rng)
            np.savez(os.path.join(a.out, "model_finetuned.npz"), mu=mu, sd=sd, use_imu=False, **net.state())
    M["minutes"] = round((time.time() - t_all) / 60, 1)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(M, f, indent=2)
    plots(hist, M, a.out)
    print("done in %.1f min -> %s" % (M["minutes"], a.out), flush=True)


def real_eval(net, real, mask, mu, sd):
    W = waves(real["piezo"][mask])
    T = (tab_raw(real["piezo"][mask], None, False) - mu) / sd
    lo, _ = forward_all(net, W, T)
    zp = lo.argmax(1)
    sw = (zp == CENTER).astype(int)
    y = (real["label"][mask] == "sweet").astype(int)
    return {"acc": float(np.mean(sw == y)), "n": int(len(y)), "correct": int(np.sum(sw == y)),
            "sweet_recall": float(np.mean(sw[y == 1] == 1)), "mishit_recall": float(np.mean(sw[y == 0] == 0)),
            "index": np.nonzero(mask)[0].tolist(), "pred_sweet": sw.tolist(),
            "zones_predicted": {ZONES[z]: int(np.sum(zp == z)) for z in range(K) if np.any(zp == z)}}


def finetune_and_test(net, a, mu, sd, tr, rng):
    real = load_real(a.real)
    trm = split_fold(real, a.real_train_fold)
    tem = split_fold(real, "B" if a.real_train_fold == "A" else "A")
    out = {"before": real_eval(net, real, tem, mu, sd)}
    print("real taps, held-out half, simulator-only CNN: %d/%d = %.2f" % (
        out["before"]["correct"], out["before"]["n"], out["before"]["acc"]), flush=True)
    y = (real["label"][trm] == "sweet").astype(np.int64)
    zl = real["zone"][trm]
    ax_, ay_ = augment(real["piezo"][trm], np.stack([y, zl], 1), a.real_copies, np.random.default_rng(a.seed))
    Wr, Tr = waves(ax_), (tab_raw(ax_, None, False) - mu) / sd
    Ws, Ts = waves(tr["piezo"]), (tab_raw(tr["piezo"], tr["imu"], False) - mu) / sd
    uvs = np.stack([tr["u"], tr["v"]], 1).astype(np.float32)
    opt = cn.Adam(net, lr=a.lr * 0.1, wd=1e-4)
    bs, br = a.batch, min(64, len(ax_))
    print("fine-tuning on %d real taps x%d augmented copies (%d have a zone label)" % (
        int(trm.sum()), a.real_copies, int((zl >= 0).sum())), flush=True)
    for ep in range(1, a.ft_epochs + 1):
        tot = 0.0
        for _ in range(a.ft_steps):
            i = rng.integers(0, len(Ws), bs)
            j = rng.integers(0, len(Wr), br)
            logits, loc = net.forward(np.concatenate([Ws[i], Wr[j]]), np.concatenate([Ts[i], Tr[j]]))
            l1, g1 = cn.zone_loss(logits[:bs], tr["zone"][i])
            l2, g2 = cn.loc_loss(loc[:bs], uvs[i], (tr["zone"][i] != MISS).astype(np.float32))
            l3, g3 = cn.partial_loss(logits[bs:], ay_[j, 0], ay_[j, 1], CENTER)
            gl = np.concatenate([g1, a.real_weight * g3])
            gc = np.concatenate([a.lam * g2, np.zeros((br, 2), np.float32)])
            net.backward(gl, gc)
            opt.step()
            tot += l1 + a.lam * l2 + a.real_weight * l3
        print("  fine-tune epoch %d  loss %.4f" % (ep, tot / a.ft_steps), flush=True)
    out["after"] = real_eval(net, real, tem, mu, sd)
    print("real taps, held-out half, after fine-tuning: %d/%d = %.2f" % (
        out["after"]["correct"], out["after"]["n"], out["after"]["acc"]), flush=True)
    return out


def plots(hist, M, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    e = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for x, key, title in ((ax[0], "loss", "CNN loss per epoch"), (ax[1], "acc", "CNN 11-zone accuracy per epoch")):
        x.plot(e, [h["train_" + key] for h in hist], color=BLUE, lw=2, label="train (augmented)")
        x.plot(e, [h["val_" + key] for h in hist], color=ORANGE, lw=2, label="validation")
        x.set_title(title, loc="left", color=INK, fontsize=11)
        x.set_xlabel("epoch", color=MUTED)
        x.grid(color=GRID, lw=0.6)
        x.legend(frameon=False)
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
    ax[1].set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "curves.png"), dpi=130)
    plt.close()
    if "test" in M:
        cm = np.asarray(M["test"]["confusion"], float)
        cm /= np.maximum(cm.sum(1, keepdims=True), 1)
        short = ["TL", "TC", "TR", "ML", "C", "MR", "BL", "BC", "BR", "frame", "miss"]
        fig, ax = plt.subplots(figsize=(6.5, 5.8))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, "%d" % round(100 * cm[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(K), short, fontsize=8)
        ax.set_yticks(range(K), short, fontsize=8)
        ax.set_xlabel("predicted zone", color=MUTED)
        ax.set_ylabel("true zone", color=MUTED)
        ax.set_title("NumPy CNN%s, simulated test set: %.0f%% correct" % (
            " + IMU" if M["use_imu"] else "", 100 * M["test"]["acc"]), loc="left", color=INK, fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(out, "confusion.png"), dpi=130)
        plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="../../data/synth")
    ap.add_argument("--out", default="../results/zone_cnn_piezo")
    ap.add_argument("--use_imu", action="store_true", help="also use the 13 post-impact IMU features")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=0.5, help="weight of the hit-point loss")
    ap.add_argument("--max_train", type=int, default=0, help="use only this many training events (0 = all)")
    ap.add_argument("--online_aug", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real", default="", help="data/labeled folder for the real-tap fine-tune/test")
    ap.add_argument("--real_train_fold", default="none", choices=["A", "B", "none"])
    ap.add_argument("--real_copies", type=int, default=30)
    ap.add_argument("--real_weight", type=float, default=1.0)
    ap.add_argument("--ft_epochs", type=int, default=4)
    ap.add_argument("--ft_steps", type=int, default=80)
    main(ap.parse_args())
