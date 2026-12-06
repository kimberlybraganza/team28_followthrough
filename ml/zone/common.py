"""Shared constants, string-bed geometry and real-data loading for impact-zone work.

Coordinates on the racket face are normalised:
    u = left/right across the face, -1 (left edge of strings) .. +1 (right edge)
    v = along the racket, -1 (throat end of strings) .. +1 (tip)
The strings are the ellipse u^2 + v^2 <= 1. The frame is the ring 1 < r <= FRAME_R.
"Left" and "right" are as seen looking at the face the piezo is taped behind
(write down which face that is when you collect real zone data).
"""
import glob
import json
import os

import numpy as np

FS = 2000            # piezo sample rate on the ESP32 (piezo.py PERIOD_US = 500)
N = 256              # samples per capture (128 ms)
TRIGGER = 250        # config.PIEZO_TRIGGER used for the real tap sessions
ADC_HALF = 2048      # bias sits at mid-scale, so values are clipped to about +/-2048
FRAME_R = 1.15       # outer edge of the frame in normalised units
CENTER_HALF = 1 / 3  # the centre ("sweet spot") cell is |u|,|v| < 1/3

ZONES = [
    "top_left", "top_center", "top_right",
    "mid_left", "center", "mid_right",
    "bottom_left", "bottom_center", "bottom_right",
    "frame", "miss",
]
Z = {name: i for i, name in enumerate(ZONES)}
STRING_ZONES = ZONES[:9]

# coarse groups used for the dashboard and for checking against the real sweet/mishit taps
COARSE = ["sweet", "off_center", "frame", "miss"]


def coarse_of(zone_idx):
    zone_idx = np.asarray(zone_idx)
    out = np.full(zone_idx.shape, 1)                 # off_center
    out[zone_idx == Z["center"]] = 0
    out[zone_idx == Z["frame"]] = 2
    out[zone_idx == Z["miss"]] = 3
    return out


def zone_of(u, v):
    """Zone index for points on the face. Points outside the frame are 'miss'."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    r = np.sqrt(u * u + v * v)
    col = np.where(u < -CENTER_HALF, 0, np.where(u > CENTER_HALF, 2, 1))
    row = np.where(v > CENTER_HALF, 0, np.where(v < -CENTER_HALF, 2, 1))
    z = row * 3 + col
    z = np.where(r > 1.0, Z["frame"], z)
    z = np.where(r > FRAME_R, Z["miss"], z)
    return z


def sample_points(zone_idx, rng):
    """Uniform random (u, v) inside each requested zone (rejection sampling).
    'miss' gets a point on the throat/handle side, below the frame."""
    zone_idx = np.asarray(zone_idx)
    u = np.zeros(len(zone_idx))
    v = np.zeros(len(zone_idx))
    todo = np.arange(len(zone_idx))
    while len(todo):
        cu = rng.uniform(-FRAME_R, FRAME_R, len(todo))
        cv = rng.uniform(-FRAME_R, FRAME_R, len(todo))
        want = zone_idx[todo]
        got = zone_of(cu, cv)
        miss = want == Z["miss"]
        ok = (got == want) & ~miss
        u[todo[ok]] = cu[ok]
        v[todo[ok]] = cv[ok]
        # misses: somewhere on the throat / shaft / handle (not on the face)
        m = todo[miss]
        u[m] = rng.uniform(-0.3, 0.3, len(m))
        v[m] = rng.uniform(-2.5, -1.2, len(m))
        todo = todo[~(ok | miss)]
    return u, v


def load_real(data_dir, only_taps=True):
    """Load hand-labelled shots from data/labeled/*.jsonl.

    Returns a dict of arrays. Only sessions with a working piezo bias are useful for
    contact work: the tap sessions (stroke == 'none', contact sweet/mishit).
    The swing sessions recorded before the bias fix are half-wave clipped at 0."""
    piezo, label, session, player, accel, fname, zone = [], [], [], [], [], [], []
    gyro_pre, gyro_post = [], []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        who = os.path.basename(path).split("_")[0]
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                s = json.loads(line)
                raw = s.get("raw") or {}
                lab = s.get("contact") or raw.get("label_contact")
                zl = raw.get("label_zone", "unknown")
                zi = Z.get(zl, -1)
                if zi >= 0:                      # zone-labelled session (see docs/zone_detection.md)
                    lab = "sweet" if zi == Z["center"] else "mishit"
                if only_taps and lab not in ("sweet", "mishit"):
                    continue
                p = raw.get("piezo")
                if not p or len(p) != N:
                    continue
                piezo.append(p)
                label.append(lab)
                session.append(s.get("session_id", -1))
                player.append(who)
                accel.append(s.get("peak_accel_g", np.nan))
                fname.append(os.path.basename(path))
                zone.append(zi)
                gyro_pre.append(raw.get("gyro_pre"))
                gyro_post.append(raw.get("gyro_post"))
    return {
        "zone": np.asarray(zone, dtype=np.int64),          # -1 = no zone label (sweet/mishit only)
        "gyro_pre": gyro_pre, "gyro_post": gyro_post,       # lists; None unless the IMU patch was on
        "piezo": np.asarray(piezo, dtype=np.float32),
        "label": np.asarray(label),
        "session": np.asarray(session),
        "player": np.asarray(player),
        "peak_accel_g": np.asarray(accel, dtype=np.float32),
        "file": np.asarray(fname),
    }


def bias_ok(piezo):
    """True for captures that swing both ways around 0 (bias divider working).
    Captures from before the bias fix never go much below 0."""
    piezo = np.asarray(piezo)
    return piezo.min(axis=-1) < -100
