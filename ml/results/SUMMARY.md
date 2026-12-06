# Impact-zone results

Generated Sun Dec  6 18:16:03 2026 by `ml/zone/summarize.py`. Everything ran on the CPU.

## 1. Real taps: sweet vs mishit (the only real check so far)

41 taps (21 sweet, 20 mishit, one player). Split into halves A/B by alternating taps; every model is trained (and the simulator calibrated) on one half and tested on the other, so no test tap is ever seen.

| Model | Correct | Accuracy | 95% CI |
|---|---|---|---|
| Today: depth-4 tree on the 4 old features (real labels only) | 34/41 | 83% | 69%-91% |
| Real labels x40 augmented, new features (boosted trees) | 36/41 | 88% | 74%-95% |
| Simulator only, zero real labels (boosted trees) | 22/41 | 54% | 39%-68% |
| Simulator only (MLP) | 24/41 | 59% | 43%-72% |
| Simulator + augmented real taps (boosted trees) | 38/41 | 93% | 81%-97% |
| NumPy CNN, simulator only | 20/41 | 49% | 34%-64% |
| NumPy CNN, simulator + fine-tuned on real taps (partial-label loss) | 35/41 | 85% | 72%-93% |

With 41 taps the intervals overlap, so differences of a few taps are not proof. Sweet and mishit were recorded in different sessions, which could flatter every row.

Where the simulator-trained trees put the real taps: `{"sweet": {"top_left": 1, "mid_left": 8, "center": 3, "mid_right": 6, "bottom_left": 1, "bottom_center": 1, "frame": 1}, "mishit": {"top_center": 1, "center": 1, "mid_right": 1, "bottom_left": 4, "bottom_center": 2, "bottom_right": 2, "frame": 7, "miss": 2}}`

## 2. Eleven zones (simulated test set, 8,800 impacts)

Simulated by `simulate.py`, calibrated to the real taps (fit loss 1.90 -> 0.41). Not yet checked against real zone labels.

| Model | Inputs | 11 zones | top/mid/bottom | left/centre/right |
|---|---|---|---|---|
| Boosted trees | 4 old firmware features | 29% | 45% | 41% |
| Boosted trees | 17 new piezo features | 49% | 80% | 49% |
| Boosted trees | piezo + post-impact IMU | 88% | 90% | 95% |
| MLP (40 epochs) | piezo features + spectrum + waveform | 63% | 88% | 64% |
| MLP (40 epochs) | same + IMU | 86% | 90% | 92% |
| NumPy CNN (25 epochs, 70573 params) | raw waveform + piezo features | 67% | 89% | 69% |
| NumPy CNN (25 epochs, 72237 params) | raw waveform + piezo + IMU | 89% | 91% | 94% |
| ESP32 tree (depth 8) | piezo | 40% | | |
| ESP32 tree (depth 8) | piezo + IMU | 72% | | |

Hit-point error (median): piezo only 6.5 cm (across 5.7, along 1.6); piezo + IMU 1.2 cm.

NumPy CNN piezo hit-point error (median): 3.6 cm.
NumPy CNN piezo + imu hit-point error (median): 1.4 cm.

### Examples per zone vs accuracy (boosted trees)

| per zone | 20 | 50 | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|
| piezo | 33% | 38% | 39% | 42% | 45% | 47% |
| piezo + IMU | 58% | 69% | 73% | 80% | 84% | 87% |


## 3. Figures

- [zone/sim_vs_real.png](zone/sim_vs_real.png): real taps vs calibrated simulator
- [zone/racket_accuracy_map.png](zone/racket_accuracy_map.png): accuracy at every point of the face
- [zone/confusion_zones.png](zone/confusion_zones.png): MLP confusion matrices
- [zone/training_curves.png](zone/training_curves.png): MLP loss/accuracy per epoch
- [zone/learning_curve.png](zone/learning_curve.png): accuracy vs examples per zone
- [zone/real_taps_check.png](zone/real_taps_check.png): real-tap check
- [zone_cnn_piezo/curves.png](zone_cnn_piezo/curves.png): CNN loss/accuracy per epoch
- [zone_cnn_piezo/confusion.png](zone_cnn_piezo/confusion.png): CNN confusion (piezo)
- [zone_cnn_piezo_imu/confusion.png](zone_cnn_piezo_imu/confusion.png): CNN confusion (piezo + IMU)

Real data used: 41 taps (mishit 20, sweet 21).
