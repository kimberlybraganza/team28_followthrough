# Follow Through: Swing smarter

EECS E4764 Artificial Intelligence of Things · Fall 2026 · Team 28
Kimberly Braganza (kb3643) · Gigi Davila (gd2788) · Yuhui Liu (yl4662)

A sensor module on the throat of a tennis racket. A piezo disc and a BMI270 IMU feed an Adafruit Feather ESP32 V2 (MicroPython), which detects each impact, runs an FFT on the vibration and classifies the shot **on the device** with two decision trees: forehand or backhand, and sweet spot or mishit. Sessions upload to a Flask server on a Google Cloud VM. A phone website shows the statistics, compares the player's shot mix with clustered professional players (Match Charting Project), and answers questions through an LLM coach grounded in database tool calls.

- **Demo video:** https://youtu.be/3PUAKELXOYc
- **Report website:** https://kimberlybraganza.github.io/team28_followthrough/ (source in `docs/`)
- **Designs:** `designs/` (architecture, final circuit diagram, piezo schematic, sensor layout, photos, poster, video slides)

## Results

| Model | 5-fold CV | Live, unseen swings |
|---|---|---|
| Contact: sweet spot vs mishit | 83% (70 hits) | 81% (26/32) |
| Stroke: forehand vs backhand | 86% (115 swings) | 91% (29/32 held out), up from 69% with the first feature; retest 18/18 recorded shots |

One player, one racket, indoor controlled hits. Full metrics: `ml/results/metrics.json` and the confusion matrices in `ml/results/`. The racket classifies forehands and backhands only; serve and volley exist in the shot schema but are not detected.

## Repository map

| Folder | Contents |
|---|---|
| `firmware/` | MicroPython for the ESP32: sampling, impact trigger, features, on-device models (`models.py`), logging, upload. Wiring and bench tests in `firmware/README.md` |
| `ml/` | Data cleaning (`split_data.py`), features, training, evaluation, export to MicroPython, pro-style clustering |
| `cloud/` | Flask API, SQLite, analytics, phone website, LLM coach (`coach/`: tools, notes retrieval, grounding check) |
| `shared/` | `shot_schema.json`, the shot-record format shared by the board, ML and cloud |
| `data/raw/` | Our recorded sessions (JSON lines, one shot per line, with raw IMU and piezo windows) |
| `designs/` | Architecture diagram, piezo circuit schematic, sensor layout, photos, poster, video slides |
| `docs/` | Report website (served by GitHub Pages) and demo checklist |

## Hardware

| Part | Notes |
|---|---|
| Adafruit Feather ESP32 V2 | MicroPython; on-board LED (GPIO13) and user button (GPIO38) |
| SparkFun Micro 6DoF BMI270 IMU | I²C 0x68 via STEMMA QT/Qwiic; needs `bmi270_config.bin` on the board |
| Piezo disc | Taped to the racket frame; full wiring in `designs/full_circuit.png` |
| 2 × 1 MΩ, 1 × 10 kΩ, 2 × Schottky diodes | On a protoboard; wiring table in `firmware/README.md` |
| 3.7 V 400 mAh LiPo | Feather JST jack |

## Reproducing the project

Requirements: Python 3.10+, `mpremote` (`pip install mpremote`), a Feather ESP32 V2 with MicroPython. The ML and cloud steps run on a laptop or any Linux VM.

### 1. Build and test the hardware

Wire the parts as in `firmware/README.md` (section 1) and run its bench tests (section 3): I²C scan, IMU test, piezo test (rest level about 1900–2200, taps give peaks of several hundred) and FFT tap test.

### 2. Set up the firmware

```bash
cd firmware
cp config.example.py config.py      # set WIFI_SSID, WIFI_PASSWORD, SERVER_URL, PLAYER
mpremote cp *.py :
mpremote cp bmi270_config.bin :
```

Key settings in `config.py`: `MODE` (`"collect"` or `"coach"`), `PIEZO_TRIGGER = 150`, `SWING_START_DPS = 150`, `REQUIRE_SWING = True`.

Usage: press RESET and keep the racket still for 1 s. Press the user button to start a session (1 blink), hit (1 blink per detected shot), press again to stop (2 blinks = uploaded, 5 = upload failed; shots stay in flash and retry next time).

### 3. Record labelled training data (collect mode)

1. In `config.py` set `MODE = "collect"` and the block's labels, e.g. `LABEL_STROKE = "forehand"` and `LABEL_CONTACT = "unknown"` for a stroke block, or `LABEL_STROKE = "none"` and `LABEL_CONTACT = "sweet"` / `"mishit"` for a contact block. Copy it to the board.
2. Record one block per label: deliberate forehands or backhands, or deliberate centre-of-strings (sweet) or frame (mishit) hits, always with the same ball.
3. Copy the shots off the board, then clear them:
   ```bash
   mpremote cp :shots.jsonl ../data/raw/board_part9_forehand.jsonl
   mpremote rm :shots.jsonl
   ```
   `split_data.py` reads files named `data/raw/board_part*.jsonl`.

Our recordings are already in `data/raw/`, so you can skip to step 4 to reproduce our models.

### 4. Clean, train, evaluate and export

```bash
cd ml
pip install -r requirements.txt
python split_data.py                              # filters bad recordings, writes ../data/labeled/
python src/train.py --data ../data/labeled        # trains both depth-4 decision trees
python src/evaluate.py --data ../data/labeled     # 5-fold CV, writes results/metrics.json + confusion plots
python src/export.py                              # writes ../firmware/models.py (plain if/else for MicroPython)
python src/check_feature_parity.py <a collect-mode shot file>   # laptop vs racket features should match
```

`split_data.py` drops: sessions recorded with a loose sensor wire (listed in `BAD`), piezo windows with a peak under 80 ADC counts above the median or stuck at the rail, and stroke "swings" under 150 °/s.

Features (identical in `ml/src/features.py` and `firmware/features.py`):
- **Stroke:** gyroscope vector averaged over the last 10 samples (100 ms) before impact, normalised (`gx_n`, `gy_n`, `gz_n`).
- **Contact:** 256-sample piezo window at 2 kHz, half-wave rectified around its median; FFT energy share in 50–150, 150–300 and 300–600 Hz; ring-down time.

Then put the models on the board and switch to coach mode:
```bash
cd ../firmware
mpremote cp features.py :features.py
mpremote cp models.py :models.py
# set MODE = "coach" in config.py, then: mpremote cp config.py :config.py
```

### 5. Pro-style clustering (optional; output already committed)

Download from https://github.com/JeffSackmann/tennis_MatchChartingProject the files `charting-{m,w}-stats-ShotTypes.csv`, `charting-{m,w}-stats-Overview.csv` and `charting-{m,w}-matches.csv` into `data/raw/mcp/`, then from the repo root:
```bash
python ml/src/train_pro_styles.py --data data/raw/mcp --out cloud/coach/pro_styles.json --k 4
```
This clusters each player's shot mix (forehand, backhand, volley, serve shares) with k-means: 359 men (silhouette 0.32) and 285 women (silhouette 0.33).

### 6. Run the cloud server

```bash
cd cloud
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # set LLM_API_KEY (Anthropic API key), DB_PATH, PORT
python app.py                   # http://localhost:8000
python tests/post_fake_shots.py http://localhost:8000   # optional sample data
```

On our Google Cloud VM (e2-small, Ubuntu 22.04, static IP, firewall rule for port 8000) the same app runs under gunicorn as a systemd service:
```bash
.venv/bin/gunicorn -b 0.0.0.0:8000 app:app
```

API: `POST /api/shots` (a shot object or a list of them; required fields `session_id`, `device_id`, `t_ms`, `stroke`, `contact`), `GET /api/sessions`, `GET /api/sessions/<id>`, `POST /api/coach`.

Uploading from a laptop instead of the board's Wi-Fi (we did this on campus Wi-Fi, which needs an enterprise login):
```bash
python3 - <<'EOF'
import json, requests
shots = [json.loads(l) for l in open("shots.jsonl") if l.strip()]
for s in shots: s.pop("raw", None)
print(requests.post("http://<server>:8000/api/shots", json=shots).json())
EOF
```

### 7. The LLM coach

`cloud/coach/` gives Claude (Anthropic API) five database tools (session summary, per-stroke stats, fatigue curve, session history, pro-style comparison) in a loop of up to five turns, adds retrieved coaching notes with their sources, and runs a grounding check after each answer. The check compares every number of 10 or more (and every decimal) in the answer with the tool results; the website labels the answer "numbers checked" or lists the numbers it could not verify.

## Limitations

One player and a small dataset; indoor controlled hits rather than rallies; contact is binary (no impact location); forehand and backhand only; battery life not measured. Impact-zone localisation was explored with simulated data on branch `test/ula-contact-localization` and is not part of the firmware.

## Notes

`firmware/config.py` and `cloud/.env` hold Wi-Fi details and the API key and are not committed; start from `config.example.py` and `.env.example`.
