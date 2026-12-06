"""Prepare old triggered hits for manual alignment with existing video or impact marks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from signals import wave

def prepare(a):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,40}',a.name):
        raise ValueError('Use a simple unique session name')
    records={}
    for line in a.log.read_text().splitlines():
        s=json.loads(line)
        if s['session_id']!=a.id or s.get('device_id',a.device)!=a.device:continue
        raw=s.get('raw') or {}
        if raw.get('piezo') is None:continue
        wave(raw['piezo'])
        k=s['t_ms']
        if k in records:raise ValueError(f'Duplicate timestamp {k}')
        records[k]=raw['piezo']
    if not records:raise ValueError('No recorded raw windows for this session and device')
    ids=sorted(records)
    trials=[dict(trial=t,target='unrecorded') for t in ids]
    p=dict(session=a.name,player=a.player,role='dev',mode=a.mode,layout='archived',trials=trials)
    p['plan_id']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    out=a.root/a.name
    out.mkdir(exist_ok=False,parents=True)
    (out/'plan.json').write_text(json.dumps(p,indent=2))
    with (out/'review.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['trial','target','observed','evidence'])
        w.writerows([t,'unrecorded','',''] for t in ids)
    with (out/f'trials_{a.name}.jsonl').open('w') as f:
        for t in ids:
            f.write(json.dumps(dict(trial=t,session=a.name,plan_id=p['plan_id'],piezo=records[t],
                                    peak_gyro_dps=None,swing_gate_dps=None))+'\n')
    print(len(ids),'recorded impacts. Match trial (board milliseconds) to footage and enter observed locations.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('log',type=Path);p.add_argument('--id',type=int,required=True)
    p.add_argument('--name',required=True);p.add_argument('--player',required=True);p.add_argument('--mode',choices=['bench','court'],required=True)
    p.add_argument('--device',default='racket-01');p.add_argument('--root',type=Path,default=Path('sessions'))
    prepare(p.parse_args())
