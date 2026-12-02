# Data

Raw downloads go in `data/raw/` (gitignored). Small hand-labeled sessions go in `data/labeled/`
as `<player>_<date>.jsonl` (one shot per line), e.g. `gigi_dec02.jsonl`.

| Dataset | Use | Where |
|---|---|---|
| IEEE DataPort tennis stroke inertial data (wrist, 50 Hz) | Pretrain / sanity-check stroke features | IEEE DataPort (search "tennis stroke inertial") |
| Aalto racket + wrist study (throat, 100 Hz) | Closest match to our sensor placement | Email the authors |
| Match Charting Project (Jeff Sackmann) | Pro shot-mix comparison for the coach | github.com/JeffSackmann/tennis_MatchChartingProject |
| Our own (Dec 2) | 30 FH / 30 BH / 20 serves per member; ~50 sweet + 50 mishit taps | `data/labeled/` |
