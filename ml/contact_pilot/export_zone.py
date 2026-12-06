"""Convert a fitted zone model to a small constants module for the Feather."""
from pathlib import Path
import argparse
import json
from signals import FEATURES

def export(model, path):
    if model.get('task')!='zone' or model['version']!=1 or model['features']!=FEATURES:
        raise ValueError('A fitted v1 zone model is required')
    keys=['classes','mean','sd','W','b','threshold']
    constants={k:model[k] for k in keys}
    path.write_text('"""Generated zone model for board/zone_runtime.py."""\nMODEL = '+repr(constants)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();export(json.loads(a.model.read_text()),a.output)
