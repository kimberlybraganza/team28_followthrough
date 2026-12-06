# Start here: Follow Through in VS Code

The whole project (firmware, cloud, ML) plus the new **impact-zone detection**: where on the
racket the ball landed (9 string cells, frame, or miss). Everything runs on a normal laptop
CPU. No GCP, GPU or PyTorch needed.

## First time (about 5 minutes)

1. Install **Python 3.10 or newer** and **VS Code**.
2. VS Code → **File → Open Folder…** → choose this folder (`team28_followthrough`).
3. When VS Code asks *"install the recommended extensions?"*, click **Install**. These are
   Python, Pylance, the Python debugger and Jupyter.
4. **Terminal → Run Task… → `1. Setup: create .venv and install packages`**. This creates
   `.venv/` and installs numpy, scipy, scikit-learn, matplotlib and pandas.
5. **Ctrl/Cmd + Shift + P → "Python: Select Interpreter"** → pick the one in `.venv`.
6. **Terminal → Run Task… → `2. Zone: quick test (3-4 min)`**. This runs every step on small
   sizes, so you know the setup works.

## The real run

**Terminal → Run Task… → `3. Zone: FULL pipeline on CPU (30-60 min)`**, or press
**Ctrl/Cmd + Shift + B**.

It runs these steps in order, and every step prints its progress:

1. Gradient check of the CNN
2. Calibrate the simulator to your real taps
3. Generate about 100k simulated impacts
4. Boosted trees and an MLP
5. Export the ESP32 model and check it matches Python
6. Train the CNN: 25 epochs for each of 2 models, plus the 2 real-tap folds
7. Write the summary

When it finishes, open **`ml/results/SUMMARY.md`**. Right-click it and choose **Open Preview**:
every number is there, with links to the figures.

If it gets interrupted, run **`Zone: resume full pipeline from the CNN step`**, or
**`Zone: one step...`** and pick a step.

**To finish faster,** shorten the CNN training from a terminal:
`python ml/zone/run_all.py --cnn_epochs 10`

**To keep the results,** save the whole `ml/results/` folder: copy it, or commit it to git. It
holds the figures, logs, `metrics.json` files, the trained CNN weights (`model.npz`) and
`SUMMARY.md`. The simulated datasets in `data/synth*` and `models_zone.pkl` are big; they are
regenerated on every run and gitignored.

To step through code, use the **Run and Debug** panel (Ctrl/Cmd + Shift + D). There is one entry
per step, such as "Zone: train NumPy CNN (piezo only)". Set breakpoints anywhere in `ml/zone/`.

## Without VS Code

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python ml/zone/run_all.py --quick
python ml/zone/run_all.py
```

## Where things are

| Path | What |
|---|---|
| `docs/zone_detection.md` | **The guide**: what was built, results, how to collect real zone data, firmware install |
| `ml/zone/` | All zone code (see `ml/zone/README.md`) |
| `ml/results/SUMMARY.md` | All results after a run |
| `ml/results/zone*/` | Figures, logs (`log.csv`, `training_log.csv`), metrics, trained CNN weights (`model.npz`) |
| `firmware/zone_*.py`, `firmware/main.py` | ESP32 side (task `Firmware: copy zone files to the ESP32`) |
| `README.md`, `cloud/`, `ml/src/`, `shared/` | The original project, unchanged |
