# Impact-zone detection: where on the racket did the ball land?

EECS E4764 · Team 28 · Follow Through · Dec 2026 · runs entirely on a laptop CPU

The racket used to answer one question: **sweet or mishit**. With this add-on it answers **where**:
nine cells on the strings (top/middle/bottom × left/centre/right), **frame**, or **miss** (the
piezo triggered but no ball hit the face). It also estimates the hit point in cm.

You have 41 usable real taps with only two labels. That's far too few to learn 11 classes, so the
pipeline works like this:

1. **Simulate.** A physics model of the racket's vibration modes can generate an impact at any
   point of the face.
2. **Calibrate.** The simulator's 14 free parameters are fitted to your real taps (system
   identification).
3. **Train.** About 100k labelled simulated impacts train boosted trees, an MLP and a **1-D
   residual CNN written from scratch in NumPy**, with fresh augmentation every epoch.
4. **Check on real taps.** Each model is calibrated and trained on half the real taps and tested
   on the other half, which it never saw.
5. **Deploy.** A small tree is exported to the ESP32 and parity-checked against Python.
6. **Collect real zone labels** (one hour of taps, section 5). This turns the simulated accuracy
   into a real one.

How to open and run it in VS Code: **`START_HERE.md`** at the top of the repo. Exact numbers from
the latest run: **`ml/results/SUMMARY.md`**.

---

## 1. What we found in the data you collected

| Files | What it is | Usable for contact/zone? |
|---|---|---|
| `kim_s11` (21 sweet), `kim_s12` (20 mishit) | Tap tests, bias circuit working, signal swings ± around 0 | **Yes**: the only real contact data |
| `kim_s2/s3/s4`, `gigi_s5/s7` (26 forehand/backhand) | Swings. The piezo never goes below 0: the 1 MΩ bias divider wasn't working yet, so every capture is half-wave clipped | No for the piezo (fine for the stroke IMU features) |
| `board_part1` session 8 (26 "sweet") | No bias at all: raw 0–4095 with slow RC drift | No (correctly left out of `labeled/`) |

**Action:** re-record real hits with the soldered board. Check that `piezo_test` rests near
~2048 raw and that taps swing both ways.

What the real spectra show (`ml/results/zone/sim_vs_real.png`):

- **Sweet taps** have a sharp peak at **273 Hz**, a mode that is strongest at the centre of the
  strings.
- **Mishit taps** have **117 Hz** (first bending mode of the frame) and **330 Hz** (torsion), plus
  more energy above 600 Hz.

This is the physics from the proposal: off-centre hits make the frame ring. The simulator's mode
frequencies come from these peaks.

---

## 2. How it works

| Step | File | What it does |
|---|---|---|
| Simulator | `simulate.py` | Builds the piezo signal from 6 vibration modes (62, 117, 273, 330, 445, ~1050 Hz). Each mode is driven by the mode-shape value at the hit point: bending flips sign top vs bottom, torsion flips sign left vs right, the string mode is largest at the centre. The model also includes the half-sine contact force (long on the strings, ~0.5 ms on the frame), the 1 MΩ bias high-pass, 2 kHz sampling without an anti-alias filter, ADC noise and clipping, and the real trigger logic (`PIEZO_TRIGGER = 250`, 256-sample window). It also simulates post-impact gyro twist and pitch. "Miss" events are handle bumps, electrical steps and swing strain. |
| Calibration | `calibrate.py` | Fits 14 parameters with an evolution strategy so that simulated centre taps match your sweet taps, and near-frame/frame taps match your mishit taps. The match covers 8 band energies, peak size and peak time. `--fold A/B` fits on half the taps for the honest test. |
| Dataset | `make_dataset.py` | Generates balanced events per class: half gentle taps, half full hits. 88k training events take about 1 minute. |
| Augmentation | `augment.py` | Real-world variation: trigger shift, gain, noise, offset, slow wander, ±2% frequency stretch. Polarity is never flipped, because the sign carries left/right information. Used offline on real taps and "online" on every training epoch. |
| Features | `zfeatures.py` = `firmware/zone_features.py` | 17 piezo features: 8 log band shares, peak, peak time, centroid, ring-down, zero crossings, signed early means, clipping. Plus 13 IMU features: gyro change at 4/8/16/32 ms, and peak accel. |
| Classic ML | `train_sklearn.py` | Boosted trees on three feature sets; an MLP trained epoch by epoch on features + log spectrum + waveform (with and without IMU); a learning curve; hit-point regression; an accuracy map over the face; the real-tap check; ESP32-size trees. |
| CNN | `cnn_numpy.py`, `train_cnn.py` | A 1-D residual CNN in **pure NumPy**: im2col convolutions, backpropagation, Adam, cosine learning rate. About 70k parameters. Inputs are the raw 128 ms waveform (2 channels) plus the tabular features. Two heads: zone (11-way, label smoothing) and (u, v) hit point (smooth-L1). Fine-tunes on real taps with a **partial-label loss**: sweet must be centre, mishit can be anything except centre. `tests/test_cnn_numpy.py` checks every gradient against finite differences (worst relative error ~1e-5). |
| ESP32 | `export_zone_model.py` → `firmware/zone_model.py` | Plain if/else trees. `check_zone_parity.py` confirms the board computes the same features (max relative difference ~6e-8) and makes the same decisions (982/982) as Python. |
| Runner | `run_all.py`, `summarize.py` | Runs all steps on Windows, macOS or Linux, logs them, and writes `ml/results/SUMMARY.md`. |

---

## 3. Results

Your run writes every number to **`ml/results/SUMMARY.md`** and the figures to `ml/results/zone*/`.
Those are the results to save and report. For reference, this is what the same code produced in my
full scikit-learn run, so you know what to expect. The simulator is random, so your numbers will
differ by a point or two.

**Eleven zones, simulated test set (8,800 impacts)**

| Model | Inputs | 11 zones | top/mid/bottom | left/centre/right |
|---|---|---|---|---|
| Boosted trees | 4 current firmware features | 29% | 45% | 41% |
| Boosted trees | 17 new piezo features | 49% | 80% | 49% |
| MLP, 40 epochs | piezo features + spectrum + waveform | 64% | 88% | 65% |
| Boosted trees | piezo + post-impact IMU | 88% | 90% | 95% |
| MLP, 40 epochs | piezo + post-impact IMU | 86% | 90% | 92% |
| NumPy CNN, 25 epochs | waveform + features (with / without IMU) | from your run | | |

**What this means.** One piezo hears *how far up or down* the hit was well. It barely hears *left
vs right*. The post-impact gyro twist fixes that (`firmware/zone_capture.py`). The IMU part is
simulated physics until you collect real data with `ZONE_IMU = True`.

**Real taps, sweet vs mishit (41 taps, 2-fold: tested only on taps the model never saw)**

| Model | Correct |
|---|---|
| Today's model: depth-4 tree on 4 old features | 34/41 = 83% |
| Simulator only, no real labels | 27–28/41 ≈ 66–68% |
| Simulator + augmented real taps (boosted trees) | 37–38/41 ≈ 90–93% |
| ESP32 `classify_contact_v2` | 35/41 = 85% |
| NumPy CNN, simulator + fine-tune (partial-label loss) | from your run (38/41 in my 3-minute quick test) |

With 41 taps the 95% confidence intervals overlap (roughly ±10–15 points), so this is
encouraging, not proof. Sweet and mishit were also recorded in different sessions, which could
flatter every row.

**Runtime.** The full run takes about 30–60 minutes on a laptop CPU, and most of it is the CNN.
Each epoch is one pass over 88k examples, and the CNN does 25 epochs for each of 2 models plus 2
smaller real-tap runs. In my 2-core sandbox one epoch took 30 s. To make it shorter, use
`python ml/zone/run_all.py --cnn_epochs 10`.

---

## 4. Running it

In VS Code: see `START_HERE.md`. The tasks are under **Terminal → Run Task…**, the debug
configurations are in the **Run and Debug** panel.

From a terminal:

```bash
python ml/zone/run_all.py --quick      # 3-4 min smoke test
python ml/zone/run_all.py              # full run, ~30-60 min on a laptop CPU
python ml/zone/run_all.py --from cnn   # resume at a step: test calibrate data sklearn export cnn summary
python ml/zone/run_all.py --only summary
```

Individual scripts take `--help`. Useful knobs:
- `train_cnn.py --epochs 40` trains longer.
- `train_cnn.py --max_train 30000` is faster.
- `make_dataset.py --train 20000` makes more data per zone.

---

## 5. Collect real zone labels (the step that makes it real), about 1 hour

**Setup**

1. Mark the strings with thin tape or a marker into a 3×3 grid: cut the strung area into thirds
   across and along.
2. Note which face the piezo is taped behind. "Left/right" is as seen looking at that face.
3. Hold the racket the way you would in play. Use a ball held in the hand or dropped from a fixed
   height (~30 cm) onto each cell. That is closer to a real hit than a finger tap.

**Config for every block** (`firmware/config.py`):

```python
MODE = "collect"; REQUIRE_SWING = False; LABEL_STROKE = "none"; LABEL_CONTACT = "unknown"
ZONE_IMU = True                     # records the post-impact gyro too
LABEL_ZONE = "top_left"             # change per block: top_left ... bottom_right, center, frame, miss
```

**Plan:** 30 events in each of the 9 cells, 30 on the frame (spread around: top, left, right,
near the throat), and 30 "miss" events (tap the handle, bump the throat on your shoe, swing with no
ball). That's 330 events. Do one session per block, and split them across two people if you can.

**Then:**

1. Upload. `cloud/tools/export_labeled.py` writes them to `data/labeled/` and keeps
   `raw.label_zone`; `load_real()` already reads it.
2. Rerun `python ml/zone/run_all.py`. The CNN fine-tune automatically uses full cross-entropy for
   zone-labelled taps and the partial-label loss for sweet/mishit-only taps.
3. Report per-zone accuracy on a held-out session or player. That is the number you can put on the
   poster as real.
4. For real hits on court: chalk or tape on the strings shows where the ball landed. Label from
   the mark, as in the build guide.

---

## 6. Firmware: install and the IMU patch

1. Run the VS Code task **`Firmware: install mpremote`** once.
2. With the board plugged in, run **`Firmware: copy zone files to the ESP32`**. Or from a terminal:
   `cd firmware && mpremote cp zone_features.py zone_model.py zone_capture.py main.py :`

What happens on the board:

- **Without config changes:** each shot gets `contact` from `classify_contact_v2` and
  `features.zone` from `classify_zone_piezo`.
  - The server needs no change: the zone sits inside the `features` JSON.
  - If `zone_model.py` is missing, the racket behaves exactly as before.
- **If `import zone_model` hits a MemoryError:** run `mpy-cross zone_model.py` on the laptop
  (installed by the same task) and copy `zone_model.mpy` instead.
- **IMU patch:** `ZONE_IMU = True` in `config.py`. Then set the axes once:
  1. Run `imu_test` and twist the handle. The gyro axis that moves most is `ROLL_AXIS` (0 = x,
     1 = y, 2 = z).
  2. Rock the head forward and back. That axis is `PITCH_AXIS`.
  3. Tap the **right** half of the strings 5 times in collect mode. If the printed `d_roll_8ms` is
     negative, set `ROLL_SIGN = -1`.
  4. Tap near the tip. `d_pitch_8ms` should be positive; if not, set `PITCH_SIGN = -1`.
- **Optional:** raise the BMI270 rate to 800 Hz so the 4/8 ms reads are fresh (see the comment in
  `zone_capture.py`).
- **Retrain before you trust `classify_zone`.** The IMU model was trained on simulated gyro
  physics. Do section 5 with `ZONE_IMU = True`, then retrain, before quoting its output.

**Website (optional):** count `features.zone` per session to draw a racket heatmap on the session
page. Add a `get_zone_map(session_id)` coach tool.

---

## 7. For the report and poster

What's new, in one line each:

- Physics-informed simulation of racket vibration, with **system identification** (14 parameters,
  evolution strategy) against real taps.
- **Sim-to-real** evaluation on a held-out split.
- **Online data augmentation** that stops the MLP overfitting (`training_curves.png`).
- A multi-task **1-D residual CNN implemented from scratch in NumPy**, backprop verified by a
  finite-difference gradient check, fine-tuned with a **partial-label loss** on weakly labelled
  real taps.
- **Sensor fusion** (piezo + post-impact gyro) that fixes the left/right blind spot of a single
  piezo, in simulation.
- Embedded deployment with a **parity test**.

Say clearly which numbers are simulated and which are real.
