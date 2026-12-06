"""Fit real binary labels and compare three methods on identical original held-out taps."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from signals import fit, predict, variants

OLD = ["band_50_150", "band_150_300", "band_300_600", "decay_ms"]


def run(path, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    files = sorted(path.glob('*.jsonl')) if path.is_dir() else [path]
    seen = set()
    for file in files:
        for line in file.read_text().splitlines():
            s = json.loads(line)
            raw = s.get('raw') or {}
            if raw.get('label_contact') not in ('sweet', 'mishit'):
                continue
            key = (s.get('device_id','racket-01'), s['session_id'], s['t_ms'])
            if key in seen:
                raise ValueError(f"Duplicate hit {key}. Choose a single curated export.")
            seen.add(key)
            rows.append(dict(label=raw['label_contact'], x=raw['piezo'], key=key,
                             old=[s['features'][k] for k in OLD]))
    y = np.array([r['label'] for r in rows])
    classes = ["mishit","sweet"]
    if min((y==c).sum() for c in classes)<5:
        raise ValueError("Need five distinct originals per binary class")
    methods = ["majority","repo_tree","softmax_real","softmax_aug6"]
    preds = {m:[] for m in methods}
    truth, log = [], []
    for fold, (train, test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(y,y),1):
        base = [rows[i] for i in train]
        tree = DecisionTreeClassifier(max_depth=4,random_state=28).fit([r['old'] for r in base],y[train])
        models = [fit(base, copies=c)[0] for c in (0,6)]
        majority = max(classes, key=lambda c: (y[train]==c).sum())
        for i in test:
            r = rows[i]
            names = [majority,tree.predict([r['old']])[0]] + [predict(m,r['x'])[0] for m in models]
            truth.append(r['label'])
            for method,name in zip(methods,names):
                preds[method].append(name)
            log.append([*r['key'],fold,r['label'],*names])
    metrics = {}
    for m,p in preds.items():
        metrics[m] = dict(correct=int(np.sum(np.array(truth)==p)),n=len(y),
                          accuracy=accuracy_score(truth,p),balanced_accuracy=balanced_accuracy_score(truth,p),
                          macro_f1=f1_score(truth,p,average='macro'), confusion_rows_true_mishit_sweet=confusion_matrix(truth,p,labels=classes).tolist())
    old_ids = len(seen)
    print(f"{old_ids} real contact-labeled hits. Five stratified, hit-level folds (exploratory).")
    print(json.dumps(metrics,indent=2))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    with (out/'held_out_predictions.csv').open('w',newline='') as f:
        w = csv.writer(f); w.writerow(['device','session','t_ms','fold','observed',*methods]); w.writerows(log)
    # Export exactly the derived windows used in the final all-data augmented refit.
    # Cross-validation above always generates its own training-only variants.
    rng = np.random.default_rng(28)
    with gzip.open(out/'training_variants.jsonl.gz', 'wt', encoding='utf-8') as f:
        for row in rows:
            for index, samples in enumerate(variants(row['x'], 6, rng)):
                if index:
                    entry = dict(parent_device=row['key'][0], parent_session=row['key'][1],
                                 parent_t_ms=row['key'][2], variant=index, contact_label=row['label'],
                                 source='augmented_final_refit_only', piezo=samples.astype(int).tolist())
                    f.write(json.dumps(entry, separators=(',', ':')) + '\n')
    fig,ax = plt.subplots(figsize=(7,4))
    traces = []
    for copies in (0,6):
        m,h = fit(rows,copies)
        (out/f'binary_aug{copies}.json').write_text(json.dumps(m,indent=2))
        ax.plot(h,label=f"{m['original_count']} real + {m['training_windows']-m['original_count']} variants")
        traces.extend((copies,e,v) for e,v in enumerate(h))
        for e in (0,10,30,60,120):
            print(f"copies={copies} epoch={e:3d} objective={h[e]:.5f}")
    ax.set(xlabel='Epoch',ylabel='Regularized training cross-entropy',title='Binary contact training on all curated taps')
    ax.legend();fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=145);plt.close(fig)
    with (out/'loss.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['copies','epoch','objective']);w.writerows(traces)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'data' / 'labeled')
    p.add_argument('--out',type=Path,default=Path('results/binary'))
    a=p.parse_args();run(a.data,a.out)
