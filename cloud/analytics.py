"""Session analytics. Formulas match the build guide."""
from statistics import mean, pstdev

STROKES = ["forehand", "backhand", "serve", "volley"]


def _cv(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2 or mean(xs) == 0:
        return 0.0
    return pstdev(xs) / mean(xs)


def _cv_score(xs):
    """1 = perfectly consistent, 0 = CV of 30% or worse."""
    return 1 - min(_cv(xs) / 0.3, 1)


def summary(shots):
    if not shots:
        return {"total": 0}
    by_stroke = {s: [x for x in shots if x["stroke"] == s] for s in STROKES}
    sweet_rate = sum(1 for x in shots if x["contact"] == "sweet") / len(shots)
    consistency = 100 * (
        0.3 * _cv_score([x["swing_speed_dps"] for x in shots])
        + 0.2 * _cv_score([x["peak_accel_g"] for x in shots])
        + 0.2 * _cv_score([x["swing_ms"] for x in shots])
        + 0.3 * sweet_rate
    )
    return {
        "total": len(shots),
        "counts": {s: len(v) for s, v in by_stroke.items()},
        "sweet_spot_rate": round(sweet_rate, 3),
        "avg_swing_speed_dps": round(mean(x["swing_speed_dps"] for x in shots), 1),
        "max_swing_speed_dps": round(max(x["swing_speed_dps"] for x in shots), 1),
        "consistency": round(consistency, 1),
    }


def fatigue_curve(shots, block_ms=10 * 60 * 1000):
    """Average swing speed and sweet-spot rate per 10-minute block."""
    if not shots:
        return []
    t0 = shots[0]["t_ms"]
    blocks = {}
    for x in shots:
        blocks.setdefault((x["t_ms"] - t0) // block_ms, []).append(x)
    out = []
    for b in sorted(blocks):
        xs = blocks[b]
        out.append({
            "block": int(b),
            "shots": len(xs),
            "avg_speed": round(mean(x["swing_speed_dps"] for x in xs), 1),
            "sweet_rate": round(sum(1 for x in xs if x["contact"] == "sweet") / len(xs), 3),
        })
    return out
