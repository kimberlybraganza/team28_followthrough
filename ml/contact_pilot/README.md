# Racket contact experiment

The augmented waveform classifier recovered 38 of 41 curated tap labels. On an older block of 26 sweet-labeled taps, it recovered only 4. Session 11 supplied all 21 curated sweet taps and session 12 supplied all 20 curated mishits, so the hit-level test shares recording conditions with training.

| Model | Correct / 41 |
|---|---:|
| Majority class per fold | 20 |
| Refit shallow tree | 29 |
| Waveform softmax | 37 |
| Waveform softmax with six training-only variants per real hit | 38 |

![Regularized training loss across 120 epochs](results/binary/learning_curve.png)

The final augmented fit used 41 originals plus 246 derived windows. Its regularized training objective fell from 0.69315 to 0.20847 over 120 epochs. The evaluation split the original hits before augmentation. The saved predictions identify the fold and timestamp of each evaluated real tap.

[Held-out predictions](results/binary/held_out_predictions.csv) · [Metrics](results/binary/metrics.json) · [Older-session check](results/binary/archive_check.json) · [Real session waveforms](results/binary/session_waveforms.png)

## Reproduce the experiment

From the repository root:

```bash
cd ml/contact_pilot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python baseline.py --out results/reproduced
```

The script reads the repository’s curated JSONL files in `data/labeled/`. Run `python score_contact.py /path/to/collect-mode.jsonl` here to classify new raw impact windows.

## Impact-location pilot

The nine-cell map is a collection design. The archive has no verified cell labels or validated zone model. Start with the bundled 24-trial middle-left, center, middle-right, frame, air, and idle worksheet. Record the observed contact using marks or clear video, including when the target was missed. The trial recorder saves no-trigger attempts so a possible air swing can be evaluated. See [the worksheet](sessions/day1_ula/review.csv) and [the racket grid](collection_map.png).

Once at least two development sessions and one independent test session have capture files and verified worksheets, run `zones.py train` on the development folders and `zones.py evaluate` on the held-out folder. The script supports both pilot and full layouts. `python zones.py --help` lists the commands. The firmware and dashboard integration is supplied as an optional patch for later hardware testing.
