"""Draw the physical annotation grid or display predicted zone counts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from signals import GRID


def draw(path, counts=None, trained_zones=None):
    fig, ax = plt.subplots(figsize=(6,7))
    ax.set_aspect('equal')
    face = Ellipse((0,0), 2,2.6, facecolor='#f2f6eb',edgecolor='#244639',linewidth=7)
    ax.add_patch(face)
    for v in [-1/3,1/3]:
        for line in [ax.axvline(v),ax.axhline(v*1.3)]:
            line.set(clip_path=face,color='#63806b',linestyle='--',linewidth=1)
    for i,name in enumerate(GRID):
        x = ((i%3)-1)*.57
        y = (1-(i//3))*.74
        label = name.replace('_','\n')
        if counts is not None:
            label += f"\n{counts.get(name,0)}" if trained_zones is None or name in trained_zones else "\nuntrained"
        ax.text(x,y,label,ha='center',va='center',fontsize=11)
    ax.plot([-.5,0,.5],[-1.14,-1.58,-1.14],color='#244639',lw=4)
    ax.plot([0,0],[-1.58,-1.89],color='#244639',lw=11)
    ax.set(xlim=(-1.18,1.18),ylim=(-2.08,1.58))
    ax.text(0,1.47,'TIP',ha='center',fontsize=9)
    ax.set_axis_off()
    ax.set_title('Marked face toward observer' if counts is None else 'Predicted impact zones · counts',fontweight='bold')
    footer = 'Rim contact = frame   •   Clear swing past the ball = air'
    if counts is not None:
        outside = ['frame','possible_air','idle_or_weak','uncertain','no_waveform']
        footer = '   '.join(f'{k.replace("_"," ")}: {counts.get(k,0)}' for k in outside)
    fig.text(.5,.035,footer,ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,1]); fig.savefig(Path(path),dpi=155); plt.close(fig)


if __name__=='__main__':
    draw('collection_map.png')
