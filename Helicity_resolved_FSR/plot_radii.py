#!/usr/bin/env python3
"""Replot saved FSR validation using fragmentation-function notation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PAPER = Path(__file__).resolve().parent / "results/radii"
HERE = Path(__file__).resolve().parent
CACHE = HERE / "data/paper_radii/fsr_plot_inputs.npz"
MANIFEST = HERE / "data/paper_radii/fsr_plot_manifest.json"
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
                values,error=data[f"{key}_mean"],data[f"{key}_se"]
                x,y=data[f"{key}_analytic_x"],data[f"{key}_analytic_y"]
                mask=(x>=edges[0])&(x<=edges[-1])
                color=COLORS[radius]
                ax.stairs(values,edges,color=color,linewidth=1.15,baseline=None)
                ax.fill_between(centers,values-error,values+error,step="mid",color=color,alpha=.18,linewidth=0)
                ax.plot(x[mask],y[mask],color=color,linestyle="--",linewidth=1.05)
                ax.errorbar(centers,data[f'{key}_weighted'],yerr=data[f'{key}_weighted_se'],fmt='.',color=color,markersize=2,elinewidth=.5)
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
            ax.text(.78 if col==0 else .3,.95,f"Initial {initial}",transform=ax.transAxes,ha='center',va='top')
            if row==1:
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
    methods=[Line2D([],[],color='black',label='Marginal shower'),
             Line2D([],[],color='black',ls='',marker='.',label='Weighted shower')]
    methods.append(Line2D([],[],color='black',ls='--',label='Mellin DGLAP'))
    axes[0,0].legend(handles=methods,loc='upper left',fontsize=8)
    axes[0,0].add_artist(axes[0,0].get_legend())
    axes[0,0].legend(handles=[Line2D([],[],color=COLORS[r],label=fr'$r_\theta={r:g}$') for r in RADII],loc='lower right',fontsize=7)
    fig.subplots_adjust(left=.12,right=.985 if plt.rcParams["text.usetex"] else .965,bottom=.105,top=.985,hspace=.09,wspace=.34)
    destination=output/'figures/fsr_helicity_polarized'
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination.with_suffix('.pdf'))
    if plt.rcParams['text.usetex']:
        subprocess.run(['pdftoppm','-singlefile','-png','-r','150',str(destination.with_suffix('.pdf')),str(destination)],check=True)
    else:
        fig.savefig(destination.with_suffix('.png'),dpi=150)
    plt.close(fig)
    print(destination.with_suffix('.pdf'))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PAPER)
    args = parser.parse_args()
    if not CACHE.exists():
        raise FileNotFoundError(f"Bundled figure input is missing: {CACHE}")
    manifest=json.loads(MANIFEST.read_text())
    if hashlib.sha256(CACHE.read_bytes()).hexdigest() != manifest["cache_sha256"]:
        raise ValueError("Saved figure inputs do not match their recorded checksum")
    use_tex = bool(shutil.which("pdflatex") and shutil.which("pdftoppm"))
    if use_tex:
        plt.switch_backend("pgf")
    plt.rcParams.update({'text.usetex':use_tex,'font.family':'serif','mathtext.fontset':'cm','font.size':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,
        'axes.linewidth':.7,'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
        'pgf.preamble':r'\usepackage{amsmath}'})
    with np.load(CACHE) as data:
        make_figure(data,args.output)
    print("Wrote fragmentation-function figures from saved numerical inputs.")


if __name__=="__main__":
    main()
