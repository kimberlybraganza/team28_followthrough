"""Leave-one-player-out evaluation + plots for the report/poster.

Usage: python src/evaluate.py --data ../data/labeled
Writes results/confusion_stroke.png, results/confusion_contact.png, results/metrics.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from train import CONTACT_FEATS, STROKE_FEATS, load

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")


def evaluate(rows, feats, label):
    rows = [r for r in rows if r.get(label) not in (None, "unknown", "none")]
    if len(rows) < 10:
        print("not enough", label, "rows:", len(rows))
        return None
    X = [[r[f] for f in feats] for r in rows]
    y = [r[label] for r in rows]
    groups = [r["player"] for r in rows]
    clf = DecisionTreeClassifier(max_depth=4)
    if len(set(groups)) > 1:
        pred = cross_val_predict(clf, X, y, groups=groups, cv=LeaveOneGroupOut())
        how = "leave-one-player-out"
    else:
        from sklearn.model_selection import StratifiedKFold
        pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        how = "5-fold (only one player)"
    acc = accuracy_score(y, pred)
    print("%s %s accuracy: %.2f (n=%d)" % (label, how, acc, len(y)))
    print(classification_report(y, pred, zero_division=0))
    ConfusionMatrixDisplay.from_predictions(y, pred, cmap="Greens", colorbar=False)
    plt.title("%s classifier, %s (acc %.0f%%)" % (label.capitalize(), how, 100 * acc))
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "confusion_%s.png" % label), dpi=200)
    plt.close()
    return {"accuracy": round(acc, 3), "n": len(y), "method": how,
            "report": classification_report(y, pred, output_dict=True, zero_division=0)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/labeled")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = load(args.data)
    metrics = {"stroke": evaluate(rows, STROKE_FEATS, "stroke"),
               "contact": evaluate(rows, CONTACT_FEATS, "contact")}
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("wrote results/metrics.json and confusion plots")
