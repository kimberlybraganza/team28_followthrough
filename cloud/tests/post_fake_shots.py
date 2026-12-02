"""Send fake shots so the website and coach can be built before the racket works.
Usage: python tests/post_fake_shots.py http://localhost:8000"""
import random
import sys
import requests

url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000") + "/api/shots"
shots, t = [], 0
for i in range(80):
    t += random.randint(10000, 20000)
    tired = i > 55
    stroke = random.choice(["forehand"] * 4 + ["backhand"] * 3 + ["serve", "volley"])
    shots.append({
        "session_id": 1, "device_id": "racket-01", "t_ms": t, "stroke": stroke, "stroke_conf": 0.8,
        "swing_speed_dps": random.gauss(1300 if tired else 1450, 120),
        "peak_accel_g": min(16, random.gauss(13, 2)), "swing_ms": int(random.gauss(420, 40)),
        "contact": "sweet" if random.random() < (0.45 if tired else 0.7) else "mishit",
        "contact_conf": 0.7,
        "features": {"band_50_150": 0.1, "band_150_300": 0.3, "band_300_600": 0.1, "decay_ms": 22},
    })
r = requests.post(url, json=shots)
print(r.status_code, r.text)
