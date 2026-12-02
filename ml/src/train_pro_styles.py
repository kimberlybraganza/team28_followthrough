import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["forehand", "backhand", "volley", "serve"]
STYLE_NAMES = {
    "forehand": "Forehand-dominant baseliner",
    "backhand": "Backhand-heavy baseliner",
    "volley": "Serve-and-volley / net player",
    "serve": "Big server",
}


def load_gender(data_dir: Path, g: str, min_matches: int) -> pd.DataFrame:
    shots = pd.read_csv(data_dir / f"charting-{g}-stats-ShotTypes.csv")
    over = pd.read_csv(data_dir / f"charting-{g}-stats-Overview.csv")
    matches = pd.read_csv(data_dir / f"charting-{g}-matches.csv")

    over = over[over["set"] == "Total"].copy()
    over["serve"] = 2 * over["serve_pts"] - over["first_in"]

    piv = shots.pivot_table(
        index=["match_id", "player"], columns="row", values="shots", aggfunc="sum"
    ).fillna(0)
    piv = piv.rename(columns={"Fgs": "forehand", "Bgs": "backhand", "Vo": "volley"})
    for c in ["forehand", "backhand", "volley"]:
        if c not in piv.columns:
            piv[c] = 0

    m = piv[["forehand", "backhand", "volley"]].join(
        over.set_index(["match_id", "player"])[["serve"]], how="inner"
    ).reset_index()

    counts = m.groupby("player").size()
    agg = m.groupby("player")[FEATURES].sum()
    agg = agg[counts.reindex(agg.index) >= min_matches]
    agg["n_matches"] = counts.reindex(agg.index)
    agg["total_shots"] = agg[FEATURES].sum(axis=1)

    hands = pd.concat([
        matches[["Player 1", "Pl 1 hand"]].set_axis(["player", "hand"], axis=1),
        matches[["Player 2", "Pl 2 hand"]].set_axis(["player", "hand"], axis=1),
    ]).dropna().drop_duplicates("player").set_index("player")["hand"]

    prof = agg[FEATURES].div(agg["total_shots"], axis=0)
    prof["n_matches"] = agg["n_matches"]
    prof["total_shots"] = agg["total_shots"]
    prof["hand"] = hands.reindex(prof.index).fillna("U")
    return prof


def name_clusters(centers_z: np.ndarray, threshold: float = 0.5) -> list[str]:
    names, used = [], {}
    for row in centers_z:
        cands = {STYLE_NAMES[f]: row[i] for i, f in enumerate(FEATURES)}
        cands["Long-rally baseliner"] = -row[FEATURES.index("serve")]
        base, score = max(cands.items(), key=lambda kv: kv[1])
        if score < threshold:
            base = "All-court baseliner"
        used[base] = used.get(base, 0) + 1
        names.append(base if used[base] == 1 else f"{base} ({used[base]})")
    return names


def train(prof: pd.DataFrame, k_values: list[int], seed: int) -> dict:
    X = prof[FEATURES].to_numpy()
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)

    scores = {}
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        scores[k] = float(silhouette_score(Z, km.labels_))
    best_k = max(scores, key=scores.get)

    km = KMeans(n_clusters=best_k, n_init=20, random_state=seed).fit(Z)
    names = name_clusters(km.cluster_centers_)
    labels = km.labels_

    clusters = []
    for c in range(best_k):
        members = prof.index[labels == c]
        clusters.append({
            "id": c,
            "name": names[c],
            "size": int(len(members)),
            "center_share": {f: round(float(prof.loc[members, f].mean()), 4) for f in FEATURES},
            "center_z": [round(float(v), 4) for v in km.cluster_centers_[c]],
            "examples": list(prof.loc[members].sort_values("n_matches", ascending=False).index[:5]),
        })

    pros = [
        {
            "name": p,
            "cluster": int(labels[i]),
            "hand": prof.loc[p, "hand"],
            "n_matches": int(prof.loc[p, "n_matches"]),
            "share": {f: round(float(prof.loc[p, f]), 4) for f in FEATURES},
            "z": [round(float(v), 4) for v in Z[i]],
        }
        for i, p in enumerate(prof.index)
    ]

    return {
        "features": FEATURES,
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_std": [float(v) for v in scaler.scale_],
        "k": best_k,
        "silhouette_by_k": {str(k): round(v, 4) for k, v in scores.items()},
        "silhouette": round(scores[best_k], 4),
        "n_players": int(len(prof)),
        "pro_average_share": {f: round(float(prof[f].mean()), 4) for f in FEATURES},
        "clusters": clusters,
        "pros": pros,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/mcp")
    ap.add_argument("--out", default="cloud/coach/pro_styles.json")
    ap.add_argument("--min-matches", type=int, default=5)
    ap.add_argument("--k", type=int, nargs="+", default=[4])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data)
    model = {"source": "Jeff Sackmann Match Charting Project (CC BY-NC-SA 4.0)"}
    for g, label in [("m", "men"), ("w", "women")]:
        prof = load_gender(data_dir, g, args.min_matches)
        model[label] = train(prof, args.k, args.seed)
        r = model[label]
        print(f"\n{label}: {r['n_players']} players, k={r['k']}, silhouette={r['silhouette']}")
        print(f"  silhouette by k: {r['silhouette_by_k']}")
        for c in r["clusters"]:
            print(f"  [{c['id']}] {c['name']:<32} n={c['size']:<4} {c['center_share']}  e.g. {', '.join(c['examples'][:3])}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
