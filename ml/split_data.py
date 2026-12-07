"""Split raw collect-mode files into data/labeled/<player>_s<session>.jsonl
and recompute the piezo features from the raw piezo window (bias-proof version).

Run from the ml folder:   python3 split_data.py
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, "src")
from features import piezo_features   # noqa: E402

BAD = {8}                                # sessions to skip entirely
RAW = "../data/raw/board_part*.jsonl"
OUT = "../data/labeled"

os.makedirs(OUT, exist_ok=True)
for old in glob.glob(os.path.join(OUT, "*.jsonl")):
    os.remove(old)

files = collections.defaultdict(list)
for path in sorted(glob.glob(RAW)):
    for line in open(path):
        if not line.strip():
            continue
        s = json.loads(line)
        r = s.get("raw", {})
        if s["session_id"] in BAD or not r:
            continue
        s["stroke"] = r.get("label_stroke", "unknown")
        s["contact"] = r.get("label_contact", "unknown")
        if r.get("piezo"):
            s.setdefault("features", {}).update(piezo_features(r["piezo"]))
        files["%s_s%d.jsonl" % (r.get("player", "x"), s["session_id"])].append(json.dumps(s))

for name, rows in sorted(files.items()):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(name, len(rows))
