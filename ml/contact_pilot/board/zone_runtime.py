"""MicroPython inference. Uses the team's firmware/features.py radix-2 or ulab FFT."""
import math
from features import _power

BANDS = ((15,50),(50,150),(150,300),(300,600),(600,1001))

def vector(samples):
    if len(samples)!=256:
        raise ValueError("Expected 256 samples")
    mu = sum(samples)/256
    x = [v-mu for v in samples]
    p = _power(x)
    nyquist = sum(x[::2])-sum(x[1::2])
    p.append(nyquist*nyquist)
    total = max(sum(p),1e-12)
    sq = [v*v for v in x]
    e = max(sum(sq),1e-12)
    peak = max(abs(v) for v in x)
    tail = 0
    for i,v in enumerate(x):
        if abs(v)>.2*peak:
            tail=i
    v = [sum(p[k] for k in range(129) if lo<=k*2000/256<hi)/total for lo,hi in BANDS]
    v.extend([sum(sq[:16])/e,sum(sq[16:64])/e,sum(sq[64:128])/e,
              sum(k*2000/256*p[k] for k in range(129))/total,tail/2,
              math.log(1+peak),math.log(1+math.sqrt(sum(sq)/256))])
    return v

def classify(samples, m):
    v=vector(samples)
    logits=list(m['b'])
    for i,number in enumerate(v):
        z=(number-m['mean'][i])/m['sd'][i]
        for j in range(len(logits)):
            logits[j]+=m['W'][i][j]*z
    best=max(range(len(logits)),key=lambda j:logits[j])
    score=1/sum(math.exp(q-logits[best]) for q in logits)
    return m['classes'][best] if score>=m['threshold'] else 'uncertain', score
