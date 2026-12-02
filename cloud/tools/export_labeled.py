"""Export collect-mode shots from the database into data/labeled/ for training.

Run on the VM (or wherever followthrough.db lives):
    python tools/export_labeled.py followthrough.db ../data/labeled
Writes one file per player and session, e.g. kim_s3.jsonl, with the hand labels
from config.py copied into 'stroke' and 'contact'.
"""
import json
import os
import sqlite3
import sys

db_path = sys.argv[1] if len(sys.argv) > 1 else "followthrough.db"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "../data/labeled"
os.makedirs(out_dir, exist_ok=True)

c = sqlite3.connect(db_path)
c.row_factory = sqlite3.Row
files = {}
n = 0
for r in c.execute("SELECT * FROM shots WHERE raw IS NOT NULL ORDER BY session_id, t_ms"):
    raw = json.loads(r["raw"])
    row = {
        "session_id": r["session_id"], "t_ms": r["t_ms"],
        "stroke": raw.get("label_stroke", "unknown"),
        "contact": raw.get("label_contact", "unknown"),
        "swing_speed_dps": r["swing_speed_dps"], "peak_accel_g": r["peak_accel_g"],
        "swing_ms": r["swing_ms"], "features": json.loads(r["features"] or "{}"),
        "raw": raw,
    }
    name = "%s_s%d.jsonl" % (raw.get("player", "unknown"), r["session_id"])
    if name not in files:
        files[name] = open(os.path.join(out_dir, name), "w")
    files[name].write(json.dumps(row) + "\n")
    n += 1
for f in files.values():
    f.close()
print("exported", n, "shots into", len(files), "files in", out_dir)
