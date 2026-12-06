"""Generate trial schedules, train on real observed zones, and score or plot new sessions."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
from sklearn.metrics import f1_score
from signals import FULL, PILOT, fit, predict, wave
from racket_map import draw

def save(path, obj):
    path.write_text(json.dumps(obj,indent=2))

def make_plan(a):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,40}',a.session) or a.reps<1:
        raise ValueError("Choose a short unique session ID, positive reps")
    labels = PILOT if a.layout=='pilot' else FULL
    rng = random.Random(f'{a.seed}:{a.session}')
    targets = []
    for _ in range(a.reps):
        block = labels + ['air', 'idle']
        rng.shuffle(block)
        targets.extend(block)
    trials = [dict(trial=i+1,target=t) for i,t in enumerate(targets)]
    meta = dict(session=a.session,player=a.player,mode=a.mode,layout=a.layout,
                role=a.role,trials=trials)
    meta['plan_id'] = hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]
    folder = Path(a.root)/a.session
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',meta)
    with (folder/'review.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['trial','target','observed','evidence'])
        w.writerows([r['trial'],r['target'],'',''] for r in trials)
    print(folder, len(trials), 'attempts. Fill observed and evidence after reviewing each trial.')

def read_session(folder, need_labels=True):
    p=json.loads((folder/'plan.json').read_text())
    path=folder/f"trials_{p['session']}.jsonl"
    valid={t['trial']:t for t in p['trials']}
    with (folder/'review.csv').open() as f:
        review=list(csv.DictReader(f))
    by_id={int(r['trial']):r for r in review}
    if set(valid)!=set(by_id) or len(by_id)!=len(review):
        raise ValueError(f'{folder}: worksheet trial IDs differ from plan')
    rows=[]
    seen=set()
    for line in path.read_text().splitlines():
        s=json.loads(line); i=s['trial']
        if i not in valid or i in seen or s['session']!=p['session'] or s['plan_id']!=p['plan_id']:
            raise ValueError(f'{folder}: repeated or mismatched capture {i}')
        seen.add(i)
        if s['piezo'] is not None:
            wave(s['piezo'])
        observed=by_id[i]['observed'].strip()
        if need_labels:
            if observed not in FULL+['air','idle','uncertain']:
                raise ValueError(f'{folder}, trial {i}: enter observed zone, air, idle, or uncertain')
            if observed!='uncertain' and not by_id[i]['evidence'].strip():
                raise ValueError(f'{folder}, trial {i}: add observer, video or mark reference')
        rows.append(dict(session=p['session'],player=p['player'],mode=p['mode'],role=p['role'],
                         trial=i,label=observed,x=s['piezo'],gyro=s['peak_gyro_dps'],gate=s['swing_gate_dps']))
    if need_labels and seen!=set(valid):
        raise ValueError(f'{folder}: {len(valid)-len(seen)} planned trials missing. Finish capture or use a complete session.')
    return rows

def usable(rows,labels):
    return [r for r in rows if r['label'] in labels and r['x'] is not None]

def classify(model,r,threshold):
    if r['x'] is None:
        if r['gyro'] is None: return 'no_waveform',None
        return ('possible_air' if r['gyro']>=r['gate'] else 'idle_or_weak'),None
    label,score=predict(model,r['x'])
    return (label if score>=threshold else 'uncertain'),score

def assess(rows,model,threshold):
    return [dict(session=r['session'],trial=r['trial'],observed=r['label'],
                 prediction=p,score=s,triggered=r['x'] is not None)
            for r in rows for p,s in [classify(model,r,threshold)]]

def measures(results,labels):
    truth_labels=labels+['air','idle']
    eligible=[r for r in results if r['observed'] in truth_labels]
    y=[r['observed'] for r in eligible]
    rename={'possible_air':'air','idle_or_weak':'idle'}
    pred=[rename.get(r['prediction'],r['prediction']) for r in eligible]
    supported=[k for k in truth_labels if k in y]
    n=len(y)
    if not n: raise ValueError("No eligible observed labels in evaluation")
    correct=sum(a==b for a,b in zip(y,pred))
    contacts=[r for r in eligible if r['observed'] in labels]
    triggered=[r for r in eligible if r['triggered']]
    accepted=[r for r in triggered if r['prediction'] in labels]
    cm={k:dict(Counter(b for a,b in zip(y,pred) if a==k)) for k in supported}
    return dict(eligible_attempts=n,omitted_uncertain_or_outside_layout=len(results)-n,
        correct=correct,accuracy=correct/n,macro_f1_on_supported_classes=f1_score(y,pred,labels=supported,average='macro',zero_division=0),
        support=dict(Counter(y)),confusion_counts_true_to_predicted=cm,
        contact_triggered=sum(r['triggered'] for r in contacts),observed_contacts=len(contacts),
        accepted_impacts=len(accepted),all_triggered=len(triggered),
        accepted_zone_correct=sum(r['observed']==r['prediction'] for r in accepted),
        no_contact_false_triggers=sum(r['triggered'] and r['observed'] in ('air','idle') for r in eligible),
        air_and_idle_attempts=sum(v in ('air','idle') for v in y))

def digest(x):
    return hashlib.sha256(wave(x).astype('<f8').tobytes()).hexdigest()

def train(a):
    rows=[r for folder in a.sessions for r in read_session(folder)]
    if any(r['role']!='dev' for r in rows): raise ValueError('Only development sessions can train')
    labels=PILOT if a.layout=='pilot' else FULL
    groups=sorted({r['session'] for r in rows})
    if len(groups)!=len(a.sessions) or len(groups)<2: raise ValueError('Need at least two distinct mixed development sessions')
    use=usable(rows,labels)
    hashes=[digest(r['x']) for r in use]
    if len(set(hashes))!=len(hashes): raise ValueError('Duplicate waveform in development files. Review capture identity.')
    scores={}
    for copies in (0,6):
        pooled=[]
        for group in groups:
            tr=[r for r in use if r['session']!=group]
            missing=set(labels)-{r['label'] for r in tr}
            if missing: raise ValueError(f'Without {group}, training lacks real triggered hits for {sorted(missing)}')
            m,_=fit(tr,copies)
            pooled+=assess([r for r in rows if r['session']==group],m,a.threshold)
        scores[str(copies)]=measures(pooled,labels)
    copies=max((0,6),key=lambda c:scores[str(c)]['macro_f1_on_supported_classes'])
    m,h=fit(use,copies)
    m.update(task='zone',threshold=a.threshold,development_sessions=groups,players=sorted({r['player'] for r in rows}),
             modes=sorted({r['mode'] for r in rows}),training_hashes=hashes)
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/'zone_model.json',m);save(a.out/'development.json',scores);save(a.out/'training_loss.json',h)
    print('Originals',len(use),'fitted windows',m['training_windows'],'chosen copies',copies)
    print('Development session-held-out macro F1',{c:round(s['macro_f1_on_supported_classes'],3) for c,s in scores.items()})
    for e in (0,30,60,120): print('epoch',e,'training objective',round(h[e],5))

def output_results(results, folder, trained_zones):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['session','trial','observed','prediction','score','triggered'])
        w.writeheader();w.writerows(results)
    draw(folder/'racket_map.png',Counter(r['prediction'] for r in results), trained_zones)

def infer(a):
    model=json.loads(a.model.read_text())
    if model.get('task')!='zone':raise ValueError('Provide a trained zone_model.json')
    if a.action=='predict-log':
        rows=[]
        for line in a.log.read_text().splitlines():
            s=json.loads(line);raw=s.get('raw') or {}
            rows.append(dict(session=s['session_id'],trial=s['t_ms'],label='',x=raw.get('piezo'),gyro=None,gate=None))
    else:
        rows=[r for folder in a.sessions for r in read_session(folder,need_labels=a.action=='evaluate')]
    if a.action=='evaluate':
        if any(r['role']!='test' or r['session'] in model['development_sessions'] for r in rows):
            raise ValueError('Final evaluation requires unseen test sessions')
        ids=[(r['session'],r['trial']) for r in rows]
        if len(ids)!=len(set(ids)):raise ValueError('Repeated test session')
        test_hashes=[digest(r['x']) for r in rows if r['x'] is not None]
        if len(test_hashes)!=len(set(test_hashes)) or set(test_hashes)&set(model['training_hashes']):
            raise ValueError('Duplicated impact waveforms. Review original trial IDs.')
    result=assess(rows,model,model['threshold'])
    output_results(result,a.out,model["classes"])
    if a.action=='evaluate':
        metrics=measures(result,model['classes'])
        metrics['by_session']={s:measures([r for r in result if r['session']==s],model['classes'])
                               for s in sorted({r['session'] for r in rows})
                               if any(r['session']==s and r['label'] in model['classes']+['air','idle'] for r in rows)}
        metrics['players_seen_in_development']=sorted({r['player'] for r in rows}&set(model['players']))
        save(a.out/'test_metrics.json',metrics);print(json.dumps(metrics,indent=2))
    print(a.out/'predictions.csv',a.out/'racket_map.png')

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    z=sub.add_parser('plan')
    for opt in ('session','player'):z.add_argument('--'+opt,required=True)
    z.add_argument('--mode',choices=['bench','court'],required=True);z.add_argument('--layout',choices=['pilot','full'],default='pilot')
    z.add_argument('--role',choices=['dev','test'],required=True);z.add_argument('--reps',type=int,default=4)
    z.add_argument('--seed',type=int,default=28);z.add_argument('--root',default='sessions')
    z=sub.add_parser('train');z.add_argument('sessions',type=Path,nargs='+');z.add_argument('--layout',choices=['pilot','full'],default='pilot')
    z.add_argument('--threshold',type=float,default=.55);z.add_argument('--out',type=Path,default=Path('results/zones'))
    for name in ('evaluate','predict','predict-log'):
        z=sub.add_parser(name);z.add_argument('--model',type=Path,required=True)
        if name=='predict-log':z.add_argument('log',type=Path)
        else:z.add_argument('sessions',nargs='+',type=Path)
        z.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.action=='plan':make_plan(a)
    elif a.action=='train':
        if not 0<=a.threshold<=1: p.error('threshold must be in [0,1]')
        train(a)
    else:infer(a)

if __name__=='__main__':main()
