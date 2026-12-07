"""Split raw collect-mode files into data/labeled/<player>_s<session>.jsonl
and recompute the piezo features from the raw piezo window (bias-proof version).

Run from the ml folder:   python3 split_data.py

Filters (so bad recordings never reach training):
  - contact shots (sweet/mishit) need a real vibration (peak >= MIN_AMP),
    a working bias (some samples below the median) and no stuck-at-rail signal
  - shots from swinging blocks need a real swing (>= MIN_SWING_DPS)
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, "src")
from features import piezo_features, swing_features   # noqa: E402

BAD = {2, 3, 4, 5, 7, 8, 27}            # sessions to skip entirely (8: no bias, 27: piezo wire off)
MIN_AMP = 80             # min vibration peak above the window median (idle noise is ~25-80)
MIN_SWING_DPS = 150      # below this it's a bump or tap, not a swing
RAW = "../data/raw/board_part*.jsonl"
OUT = "../data/labeled"


def piezo_ok(w):
    body = w[1:]                                   # skip the trigger sample
    if not body:
        return False
    med = sorted(body)[len(body) // 2]
    peak = max(v - med for v in body)
    top = max(body)
    stuck = sum(1 for v in body if v == top) > 0.2 * len(body)
    return peak >= MIN_AMP and not stuck


os.makedirs(OUT, exist_ok=True)
for old in glob.glob(os.path.join(OUT, "*.jsonl")):
    os.remove(old)

files = collections.defaultdict(list)
dropped = collections.Counter()
for path in sorted(glob.glob(RAW)):
    for line in open(path):
        if not line.strip():
            continue
        s = json.loads(line)
        r = s.get("raw", {})
        if s["session_id"] in BAD or not r:
            dropped["bad session / no raw"] += 1
            continue
        s["stroke"] = r.get("label_stroke", "unknown")
        s["contact"] = r.get("label_contact", "unknown")
        swing = s.get("swing_speed_dps", 0)
        if s["stroke"] in ("forehand", "backhand") and swing < MIN_SWING_DPS:
            dropped["not a real swing"] += 1
            continue
        w = r.get("piezo") or []
        if s["contact"] in ("sweet", "mishit") and not piezo_ok(w):
            dropped["dead or stuck piezo"] += 1
            continue
        if w:
            s.setdefault("features", {}).update(piezo_features(w))
        if r.get("imu"):
            sw = swing_features(r["imu"], s.get("peak_accel_g", 0.0))
            s.setdefault("features", {}).update({k: sw[k] for k in ("gx_n", "gy_n", "gz_n")})
        files["%s_s%d.jsonl" % (r.get("player", "x"), s["session_id"])].append(json.dumps(s))

for name, rows in sorted(files.items()):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(name, len(rows))
print("dropped:", dict(dropped))
