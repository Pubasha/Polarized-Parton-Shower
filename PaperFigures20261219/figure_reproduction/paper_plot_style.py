"""Shared publication typography, with TeX-rendered Latin Modern text and mathematics."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'provenance' / 'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'provenance' / 'cache'))
if Path('/Library/TeX/texbin').is_dir():
    os.environ['PATH'] = '/Library/TeX/texbin' + os.pathsep + os.environ.get('PATH', '')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

WIDTH = 430.206 / 72.27
SINGLE_WIDTH = .70 * WIDTH
COLORS = {'born':'#0072B2', 'shower':'#D55E00', 'angular':'#126E82',
          'kt':'#D16A32', 'virtuality':'#6B6F24', 'exact':'#A93751'}
R_COLORS = {.8:'#6750a4', .6:'#d56013', .2:'#148774'}
SETTINGS = {
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}',
    'font.family':'serif', 'font.serif':['Computer Modern Roman'],
    'font.size':10, 'axes.labelsize':10, 'axes.titlesize':10,
    'legend.fontsize':9, 'xtick.labelsize':9, 'ytick.labelsize':9,
    'axes.linewidth':.7, 'xtick.direction':'in', 'ytick.direction':'in',
    'xtick.top':True, 'ytick.right':True, 'xtick.major.width':.7,
    'ytick.major.width':.7, 'lines.linewidth':1.25,
    'legend.frameon':False, 'legend.handlelength':1.8,
    'legend.labelspacing':.25, 'legend.borderaxespad':.5,
    'savefig.dpi':200, 'pdf.fonttype':42, 'ps.fonttype':42,
}

def configure():
    plt.rcParams.update(SETTINGS)

def panel_label(ax, label, x=.96, y=.96, ha='right'):
    return ax.text(x,y,label,transform=ax.transAxes,ha=ha,va='top',fontsize=10)

def series(ax, edges, value, error=None, color=None, label=None, ls='-', alpha=.18):
    value=np.asarray(value)
    ax.stairs(value,edges,baseline=None,color=color,label=label,ls=ls,lw=1.25)
    if error is not None:
        error=np.asarray(error)
        ax.fill_between(edges,np.r_[value-error,(value-error)[-1]],
                        np.r_[value+error,(value+error)[-1]],step='post',
                        color=color,alpha=alpha,lw=0)

def grid(ax):
    ax.grid(axis='y',alpha=.15,lw=.45)

def save(fig,name):
    """Keep the declared page size so inclusion does not silently rescale fonts."""
    destination=ROOT/'figures'/name
    fig.canvas.draw()
    bbox=fig.get_tightbbox(fig.canvas.get_renderer())
    bounds=[float(bbox.x0),float(bbox.y0),float(bbox.x1),float(bbox.y1)]
    clipped=(bbox.x0 < -.001 or bbox.y0 < -.001 or bbox.x1 > fig.get_figwidth()+.001 or bbox.y1 > fig.get_figheight()+.001)
    if clipped:
        raise ValueError(f"Figure text exceeds the declared canvas: {name} {bounds}")
    fig.savefig(destination.with_suffix('.pdf'))
    fig.savefig(destination.with_suffix('.png'),dpi=200)
    fonts=sorted({text.get_fontsize() for text in fig.findobj(matplotlib.text.Text) if text.get_text()})
    record=dict(figure=name, width_inches=float(fig.get_figwidth()),height_inches=float(fig.get_figheight()),
                latex=True,font='Latin Modern',font_sizes_pt=fonts,
                tight_bounds_inches=bounds,clipping_check_passed=not clipped,
                legends='Inside axes only. Method descriptions may be placed in the caption.',
                pdf_sha256=hashlib.sha256(destination.with_suffix('.pdf').read_bytes()).hexdigest())
    (ROOT/'provenance'/f'{name}_typography.json').write_text(json.dumps(record,indent=2)+'\n')
    plt.close(fig)
    print(destination.with_suffix('.pdf'),flush=True)
