"""Read the two board logs and curated exports from the team's original zip, without extraction."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from signals import predict

def read(z,folder):
    shots={}
    for name in sorted(z.namelist()):
        if f'/data/{folder}/' not in name or not name.endswith('.jsonl'): continue
        for l in z.read(name).splitlines():
            s=json.loads(l); key=(s['device_id'],s['session_id'],s['t_ms'])
            if key in shots: raise ValueError(f'Duplicate record {key}')
            shots[key]=s
    return shots

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--model',type=Path,default=Path('results/binary/binary_aug6.json'))
    p.add_argument('--out',type=Path,default=Path('results/binary/archive_check.json'))
    a=p.parse_args()
    with ZipFile(a.archive) as z: raw,curated=read(z,'raw'),read(z,'labeled')
    model=json.loads(a.model.read_text())
    overlap=raw.keys()&curated.keys()
    assert all(raw[k]['raw']['piezo']==curated[k]['raw']['piezo'] for k in overlap)
    info=dict(raw_unique=len(raw),curated_unique=len(curated),shared=len(overlap),
              onboard_contact_predictions=dict(Counter(r['contact'] for r in raw.values())),
              raw_only_by_session={})
    for sid in sorted({k[1] for k in raw.keys()-curated.keys()}):
        items=[raw[k]['raw'] for k in raw.keys()-curated.keys() if k[1]==sid]
        waves=np.array([r['piezo'] for r in items])
        info['raw_only_by_session'][sid]=dict(n=len(waves),nonnegative=int((waves.min(axis=1)>=0).sum()),
            peak_equals_4095=int((waves.max(axis=1)==4095).sum()),
            human_block_labels=dict(Counter(r['label_contact'] for r in items)),
            fitted_aug6_predictions=dict(Counter(predict(model,x)[0] for x in waves)))
    print(json.dumps(info,indent=2));a.out.write_text(json.dumps(info,indent=2))
