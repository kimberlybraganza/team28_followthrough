import json
import math
from collections import Counter
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("pro_styles.json")
STROKES = ["forehand", "backhand", "volley", "serve"]
_model = None


def _load():
    global _model
    if _model is None:
        _model = json.loads(MODEL_PATH.read_text())
    return _model


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def shot_mix(shots):
    counts = Counter(s.get("stroke") for s in shots if s.get("stroke") in STROKES)
    total = sum(counts.values())
    share = {k: (counts[k] / total if total else 0.0) for k in STROKES}
    return {"counts": {k: counts[k] for k in STROKES}, "total": total, "share": share}


def compare_to_pros(shots, gender="men", hand=None, session_type="free_play",
                    min_shots=20, n_nearest=3):
    m = _load()[gender]
    mix = shot_mix(shots)

    if mix["total"] < min_shots:
        return {"ok": False, "reason": f"need at least {min_shots} classified shots, have {mix['total']}"}

    x = [mix["share"][f] for f in m["features"]]
    z = [(v - mu) / sd for v, mu, sd in zip(x, m["scaler_mean"], m["scaler_std"])]

    ranked = sorted(m["clusters"], key=lambda c: _dist(z, c["center_z"]))
    best = ranked[0]
    d1, d2 = _dist(z, ranked[0]["center_z"]), _dist(z, ranked[1]["center_z"])
    confidence = round(1 - d1 / (d1 + d2), 2) if d1 + d2 else 1.0

    pool = [p for p in m["pros"] if hand is None or p["hand"] == hand] or m["pros"]
    nearest = sorted(pool, key=lambda p: _dist(z, p["z"]))[:n_nearest]

    diffs = {f: round(mix["share"][f] - best["center_share"][f], 3) for f in m["features"]}
    biggest = max(diffs, key=lambda f: abs(diffs[f]))

    result = {
        "ok": True,
        "player_shot_count": mix["total"],
        "player_counts": mix["counts"],
        "player_share_pct": {f: round(100 * mix["share"][f], 1) for f in STROKES},
        "pro_average_share_pct": {f: round(100 * v, 1) for f, v in m["pro_average_share"].items()},
        "style": best["name"],
        "style_confidence": confidence,
        "style_share_pct": {f: round(100 * v, 1) for f, v in best["center_share"].items()},
        "diff_vs_style_pct_points": {f: round(100 * v, 1) for f, v in diffs.items()},
        "biggest_difference": biggest,
        "nearest_pros": [
            {"name": p["name"], "hand": p["hand"],
             "share_pct": {f: round(100 * v, 1) for f, v in p["share"].items()}}
            for p in nearest
        ],
        "model_silhouette": m["silhouette"],
    }
    if session_type == "drill":
        result["warning"] = "drill session: shot mix reflects the drill plan, not playing style"
    return result


TOOL_SCHEMA = {
    "name": "compare_to_pros",
    "description": (
        "Compare the player's shot mix (forehand/backhand/volley/serve shares) in a session "
        "with professional players from the Match Charting Project. Returns the closest pro "
        "playing style, the nearest pros, and the stroke that differs most. Only meaningful "
        "for free-play or match-play sessions."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"session_id": {"type": "integer"}},
        "required": ["session_id"],
    },
}
