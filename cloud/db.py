"""SQLite storage for shots and sessions."""
import json
import os
import sqlite3

DB_PATH = os.environ.get("DB_PATH", "followthrough.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS shots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    t_ms INTEGER NOT NULL,
    stroke TEXT,
    stroke_conf REAL,
    swing_speed_dps REAL,
    peak_accel_g REAL,
    swing_ms INTEGER,
    contact TEXT,
    contact_conf REAL,
    features TEXT,
    raw TEXT,
    received_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_shots_session ON shots(device_id, session_id);
"""

COLS = ["session_id", "device_id", "t_ms", "stroke", "stroke_conf", "swing_speed_dps",
        "peak_accel_g", "swing_ms", "contact", "contact_conf"]


def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init():
    with conn() as c:
        c.executescript(SCHEMA)


def insert_shots(shots):
    with conn() as c:
        for s in shots:
            vals = [s.get(k) for k in COLS]
            vals.append(json.dumps(s.get("features", {})))
            vals.append(json.dumps(s["raw"]) if "raw" in s else None)
            c.execute("INSERT INTO shots (%s, features, raw) VALUES (%s)"
                      % (", ".join(COLS), ", ".join("?" * (len(COLS) + 2))), vals)


def sessions():
    with conn() as c:
        rows = c.execute("""SELECT device_id, session_id, COUNT(*) AS shots,
                                   MIN(received_at) AS started
                            FROM shots GROUP BY device_id, session_id
                            ORDER BY started DESC""").fetchall()
    return [dict(r) for r in rows]


def shots_for(session_id, device_id="racket-01"):
    with conn() as c:
        rows = c.execute("""SELECT * FROM shots WHERE session_id=? AND device_id=?
                            ORDER BY t_ms""", (session_id, device_id)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["features"] = json.loads(d["features"] or "{}")
        d.pop("raw", None)
        out.append(d)
    return out
