"""Train stroke + contact classifiers on labeled shots (JSON lines from the racket).

Usage: python src/train.py --data ../data/labeled
Each labeled file: one shot per line, with 'stroke' and 'contact' set by hand.
Evaluation: leave-one-player-out (filename prefix = player).
"""
import argparse
import glob
import json
import os
import pickle

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

STROKE_FEATS = ["swing_speed_dps", "peak_accel_g", "swing_ms", "gx_n", "gy_n", "gz_n"]
CONTACT_FEATS = ["band_50_150", "band_150_300", "band_300_600", "decay_ms"]


def load(folder):
    rows = []
    for path in glob.glob(os.path.join(folder, "*.jsonl")):
        player = os.path.basename(path).split("_")[0]
        with open(path) as f:
            for line in f:
                s = json.loads(line)
                s.update(s.get("features", {}))
                s["player"] = player
                rows.append(s)
    return rows


def fit(rows, feats, label):
    rows = [r for r in rows if r.get(label) not in (None, "unknown", "none")]
    if not rows:
        print("no labeled rows for", label)
        return None
    X = [[r[f] for f in feats] for r in rows]
    y = [r[label] for r in rows]
    groups = [r["player"] for r in rows]
    clf = DecisionTreeClassifier(max_depth=4)   # small so it fits on the ESP32
    if len(set(groups)) > 1:
        scores = cross_val_score(clf, X, y, groups=groups, cv=LeaveOneGroupOut())
        print("%s leave-one-player-out accuracy: %.2f" % (label, scores.mean()))
    clf.fit(X, y)
    return clf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/labeled")
    args = ap.parse_args()
    rows = load(args.data)
    print(len(rows), "labeled shots")
    models = {"stroke": (fit(rows, STROKE_FEATS, "stroke"), STROKE_FEATS),
              "contact": (fit(rows, CONTACT_FEATS, "contact"), CONTACT_FEATS)}
    if None in (models["stroke"][0], models["contact"][0]):
        raise SystemExit("need both stroke-labeled and contact-labeled data")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "models.pkl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(models, f)
    print("saved results/models.pkl")
