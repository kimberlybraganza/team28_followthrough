# ml/zone: impact-zone detection (CPU only)

Where did the ball land? 9 string cells, frame, or miss. Simulator calibrated to the real taps,
scikit-learn models, a NumPy CNN (no PyTorch, no GPU), ESP32 export.

Full guide: **docs/zone_detection.md**. Results after a run: **ml/results/SUMMARY.md**.

```bash
python ml/zone/run_all.py --quick     # 3-4 min smoke test
python ml/zone/run_all.py             # full pipeline, ~30-60 min on a laptop CPU
python ml/zone/run_all.py --from cnn  # resume from a step
```
In VS Code: Terminal > Run Task... > "Zone: ..." (see .vscode/tasks.json).

| File | Role |
|---|---|
| `run_all.py` | runs every step below in order, logs to `ml/results/zone/run_all.log` |
| `simulate.py` | physics-informed piezo + IMU simulator |
| `calibrate.py` | fits the simulator to your real taps (`sim_params*.json`) |
| `plot_calibration.py` | real vs simulated spectra figure |
| `make_dataset.py` | writes `data/synth*/{train,val,test}.npz` |
| `augment.py` | realistic augmentation for real and simulated captures |
| `zfeatures.py` | 17 piezo + 13 IMU features (mirror of `firmware/zone_features.py`) |
| `train_sklearn.py` | boosted trees + MLP + learning curve + face map + real-tap check |
| `cnn_numpy.py` | the 1-D residual CNN: layers, backprop, Adam, losses (pure NumPy) |
| `train_cnn.py` | trains the CNN, per-epoch log, real-tap fine-tune with partial-label loss |
| `export_zone_model.py` | writes `firmware/zone_model.py` (ESP32 trees) |
| `check_zone_parity.py` | ESP32 vs Python features and predictions |
| `summarize.py` | writes `ml/results/SUMMARY.md` |
| `tests/test_cnn_numpy.py` | finite-difference gradient check of the CNN |
