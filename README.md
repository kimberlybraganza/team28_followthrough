# Follow Through 

> **New (Dec 2026): impact-zone detection + VS Code setup.** Open `START_HERE.md` first.
> Guide: `docs/zone_detection.md`. Everything runs on a laptop CPU.

EECS E4764 AIoT · Team 28 · Kimberly Braganza · Gigi Davila · Yuhui Liu

A throat-mounted tennis racket sensor (Feather ESP32 V2 + ICM-20948 IMU + piezo) that detects
shots, classifies strokes, judges sweet-spot contact with an on-device FFT, uploads to a Google
Cloud VM, and shows stats plus an LLM coach on a phone website.

## Repo map

| Folder | Owner | What lives there |
|---|---|---|
| `shared/` | everyone | `shot_schema.json`: the shot-record contract. Change only with all three in the loop. |
| `firmware/` | CE/EE #1 (`net.py`: CE/EE #2) | MicroPython for the ESP32 |
| `cloud/` | CE/EE #2 (`coach/`: AI/data) | Flask API, SQLite, phone website, LLM coach |
| `ml/` | AI/data | Public data loaders, features, training, model export |
| `data/` | AI/data | Download notes; raw data is gitignored |
| `docs/` | everyone | Wiring, poster, demo checklist |

## Quick start

### Cloud (on the GCP VM or your laptop)
```bash
cd cloud
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put the real LLM key in .env
python app.py                 # serves on http://0.0.0.0:8000
python tests/post_fake_shots.py http://localhost:8000   # sends sample shots
```
Open `http://<VM-IP>:8000/` on a phone.

### Firmware
See `firmware/README.md` for wiring, flashing, bench tests and on-court tuning.

### ML
```bash
cd ml
pip install -r requirements.txt
python src/train.py --data ../data/labeled   # trains, prints accuracy, saves model
python src/export.py                          # writes ../firmware/models.py
```

## Rules of the road
- `main` always works. Branch as `firmware/...`, `cloud/...`, `ml/...` and open a PR.
- Merge at least once a day, before the evening end-to-end check.
- `ml/src/features.py` and `firmware/features.py` must compute the same numbers:
  run `ml/src/check_feature_parity.py` after changing either one.
- Never commit `.env`, `firmware/config.py`, or anything in `data/raw/`.
