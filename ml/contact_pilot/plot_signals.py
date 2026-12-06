"""Plot a reproducibly selected real impact from each contact-labeled session."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from check_recordings import read

def plot(archive, output):
    with ZipFile(archive) as z:
        rows=read(z,'raw')
    fig,axes=plt.subplots(3,1,figsize=(7.0,4.45),sharex=True)
    for ax,sid in zip(axes,[11,12,8]):
        candidates=[(k,s['raw']['piezo']) for k,s in rows.items() if k[1]==sid]
        spread=np.array([np.std(x) for k,x in candidates])
        k,x=candidates[int(np.argmin(abs(spread-np.median(spread))))]
        ax.plot(np.arange(256)/2,x,lw=1,color='#205d58')
        ax.axhline(0,color='#789894',lw=.5)
        ax.set_title(f"Session {sid}  ·  {rows[k]['raw']['label_contact']} block  ·  t = {k[2]} ms",loc='left',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    axes[-1].set_xlabel('Milliseconds after trigger')
    fig.supylabel('Recorded ADC counts · axes scaled per session',fontsize=9)
    fig.tight_layout();fig.savefig(output,dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--out',type=Path,default=Path('results/binary/session_waveforms.png'))
    a=p.parse_args();plot(a.archive,a.out)
