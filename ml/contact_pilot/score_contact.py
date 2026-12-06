"""Run a trained binary contact model on original collect-mode JSONL records."""
import argparse
import json
from pathlib import Path
from signals import predict

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('log',type=Path)
    p.add_argument('--model',type=Path,default=Path('results/binary/binary_aug6.json'))
    a=p.parse_args();m=json.loads(a.model.read_text())
    if set(m['classes'])!={'sweet','mishit'}:raise ValueError('Expected a binary contact model')
    for line in a.log.read_text().splitlines():
        s=json.loads(line);x=(s.get('raw') or {}).get('piezo')
        label,score=('no_waveform',None) if x is None else predict(m,x)
        print(json.dumps(dict(session_id=s['session_id'],t_ms=s['t_ms'],predicted_contact=label,
                              model_score=score)))
