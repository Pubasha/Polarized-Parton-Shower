#!/usr/bin/env python3
"""Replot saved FSR validation using fragmentation-function notation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PAPER = Path(__file__).resolve().parent / "results/radii"
HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "fsr_matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np

import subprocess
import shutil
WIDTH = 430.206 / 72.27

RADII = (.8,.6,.2)
COLORS = {.8:"#6750a4", .6:"#d56013", .2:"#148774"}


def transform(x):
    x=np.asarray(x,dtype=float)
    safe=np.maximum(x,1e-15)
    return np.where(x<=.1,.4*np.log(safe/.001)/np.log(100),.4+.6*(x-.1)/.9)


def inverse(v):
    v=np.asarray(v,dtype=float)
    return np.where(v<=.4,.001*np.exp(v*np.log(100)/.4),.1+.9*(v-.4)/.6)


def make_figure(data, output):
    fig,axes=plt.subplots(2,2,figsize=(WIDTH,4.35),sharex=True)
    for col,initial in enumerate(("u","g")):
        for row,component in enumerate(("sigma","gluon")):
            ax=axes[row,col]
            all_values=[]
            for radius in RADII:
                key=f"{initial}_{component}_R{radius:.1f}"
                edges=data[f"{key}_edges"]
                centers=np.where(edges[1:]<=.1,np.sqrt(edges[:-1]*edges[1:]),.5*(edges[:-1]+edges[1:]))
                values,error=data[f"{key}_weighted"],data[f"{key}_weighted_se"]
                x,y=data[f"{key}_analytic_x"],data[f"{key}_analytic_y"]
                mask=(x>=edges[0])&(x<=edges[-1])
                color=COLORS[radius]
                ax.stairs(values,edges,color=color,linewidth=1.15,baseline=None)
                ax.fill_between(centers,values-error,values+error,step="mid",color=color,alpha=.18,linewidth=0)
                ax.plot(x[mask],y[mask],color=color,linestyle="--",linewidth=1.05)
                all_values.extend([values-error,values+error,y[mask]])
            ax.set_xscale("function",functions=(transform,inverse))
            ax.set_xlim(.001,1.0)
            ticks=(.001,.01,.1,.4,.6,.8,1)
            ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
            ax.xaxis.set_major_formatter(ticker.FixedFormatter([r"$10^{-3}$",r"$10^{-2}$",r"$10^{-1}$","0.4","0.6","0.8","1.0"]))
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.axvline(.1,color=".6",linestyle=":",linewidth=.65,zorder=0)
            ax.grid(alpha=.17)
            ax.tick_params(direction="in",top=True,right=True)
            species=r"\Sigma" if component=="sigma" else "g"
            symbol=r"\Delta D"
            ax.set_ylabel(fr"${symbol}_{{{initial}}}^{{{species}}}(x,t)$")
            if row==0:
                ax.text(.78 if col==0 else .3,.95,f"Initial {initial}",transform=ax.transAxes,ha='center',va='top')
            else:
                ax.set_xlabel(r"$z$")
            joined=np.concatenate(all_values)
            if component=="sigma":
                ax.set_yscale("symlog",linthresh=.025,linscale=.8)
                ax.axhline(0,color=".3",linewidth=.7)
                ax.set_ylim(min(joined.min()*1.2,-.025),joined.max()*1.35)
            else:
                ax.set_yscale("log")
                positive=joined[joined>0]
                ax.set_ylim(positive.min()*.75,positive.max()*1.4)
    from matplotlib.lines import Line2D
    methods=[Line2D([],[],color='black',label='Weighted shower')]
    methods.append(Line2D([],[],color='black',ls='--',label='Mellin DGLAP'))
    axes[0,0].legend(handles=methods,loc='upper left',fontsize=8)
    axes[0,0].add_artist(axes[0,0].get_legend())
    axes[0,0].legend(handles=[Line2D([],[],color=COLORS[r],label=fr'$r_\theta={r:g}$') for r in RADII],loc='lower right',fontsize=7)
    fig.subplots_adjust(left=.12,right=.985 if plt.rcParams["text.usetex"] else .965,bottom=.105,top=.985,hspace=.09,wspace=.34)
    destination=output/'figures/fsr_weighted_polarized'
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination.with_suffix('.pdf'))
    converter = shutil.which('pdftoppm')
    if converter is None:
        converter = next((str(p) for p in (Path('/opt/homebrew/bin/pdftoppm'),
                         Path('/usr/local/bin/pdftoppm')) if p.is_file() and os.access(p, os.X_OK)), None)
    if converter:
        subprocess.run([converter,'-singlefile','-png','-r','150',
                        str(destination.with_suffix('.pdf')),str(destination)],check=True)
    else:
        try:
            import pymupdf
        except ImportError:
            print('PDF saved successfully. PNG preview skipped: install with '
                  '`python3 -m pip install pymupdf` and rerun this plotting command.')
        else:
            with pymupdf.open(str(destination.with_suffix('.pdf'))) as document:
                document[0].get_pixmap(dpi=150).save(str(destination.with_suffix('.png')))
    plt.close(fig)
    print(destination.with_suffix('.pdf'))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/radii")
    parser.add_argument("--data", type=Path, default=HERE / "data/radii")
    args = parser.parse_args()
    from plot_one_gev import analytic_curves
    manifest=json.loads((args.data/'manifest.json').read_text())
    if manifest['clock']!='polarized_target_S':
        raise ValueError('Expected target-clock data')
    expected={(r['initial'],r['radius']):r['weighted_events'] for r in manifest['records']}
    if set(expected)!={(i,r) for i in ('u','g') for r in RADII}:
        raise ValueError('All six samples must be complete before plotting')
    data={}
    q=float(manifest['Q'])
    for radius in RADII:
        qr=q*radius
        curves=analytic_curves(q,qr,args.data/'analytic'/f'mellin_Q{q:.6f}_QR{qr:.6f}.npz')
        for initial,parent in (('u',1),('g',0)):
            path=args.data/'jet'/f'jet:modevariableflavourfrozenheavy:Q{q:.6f}:QR{qr:.6f}:pp{parent}.npy'
            spectrum=np.load(path,allow_pickle=True).item()
            if spectrum.get('clock')!='polarized_target_S' or spectrum['nevents']!=expected[initial,radius]:
                raise ValueError(f'Incomplete or wrong-clock spectrum: {path}')
            for component,field in (('sigma','JSigma'),('gluon','Jg')):
                key=f'{initial}_{component}_R{radius:.1f}'
                data[key+'_edges']=spectrum['edges']
                data[key+'_weighted']=spectrum[field]
                data[key+'_weighted_se']=spectrum[field+'_error']
                data[key+'_analytic_x']=curves['z']
                data[key+'_analytic_y']=curves[f'{initial}_{component}']
    plt.switch_backend('pgf')
    plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.size':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,
        'axes.linewidth':.7,'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
        'pgf.preamble':r'\usepackage{amsmath}'})
    make_figure(data,args.output)
    print("Wrote fragmentation-function figures from saved numerical inputs.")


if __name__=="__main__":
    main()
