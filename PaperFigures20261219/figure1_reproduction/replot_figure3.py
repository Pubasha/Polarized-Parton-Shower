#!/usr/bin/env python3
"""Reproduce the consolidated Figure 1 from the former Figure 3.

The saved numerical arrays, binning and errors are preserved.
Panel annotations and tick labels use the manuscript's Computer Modern fonts.
No shower generation, normalization change or rebinning is performed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "fsr_plot_inputs.npz"
EXPECTED_CACHE_SHA256 = "0b5e7dbef9cf5e6a94f8342632b7766c5f3f731b3be9cff6358d2a67dba2e84a"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "matplotlib_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / "cache"))
if Path("/Library/TeX/texbin").is_dir():
    os.environ["PATH"] = "/Library/TeX/texbin" + os.pathsep + os.environ.get("PATH", "")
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
            ax.xaxis.set_major_formatter(ticker.FixedFormatter([r"$10^{-3}$",r"$10^{-2}$",r"$10^{-1}$",r"$0.4$",r"$0.6$",r"$0.8$",r"$1.0$"]))
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.axvline(.1,color=".6",linestyle=":",linewidth=.65,zorder=0)
            ax.grid(alpha=.17)
            ax.tick_params(direction="in",top=True,right=True)
            species=r"\Sigma" if component=="sigma" else "g"
            symbol=r"\Delta D"
            ax.set_ylabel(fr"${symbol}_{{{initial}}}^{{{species}}}(z,t)$")
            ax.text(.78 if col==0 else .3,.95,fr"Initial ${initial}$",transform=ax.transAxes,ha='center',va='top',fontsize=9)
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
    methods=[Line2D([],[],color='black',label='Helicity-resolved\nshower'),
             Line2D([],[],color='black',ls='',marker='.',label='Weighted shower')]
    methods.append(Line2D([],[],color='black',ls='--',label='Mellin DGLAP'))
    axes[0,0].legend(handles=methods,loc='upper left',fontsize=8)
    axes[0,0].add_artist(axes[0,0].get_legend())
    axes[0,0].legend(handles=[Line2D([],[],color=COLORS[r],label=fr'$r_\theta={r:g}$') for r in RADII],loc='lower right',fontsize=7)
    fig.subplots_adjust(left=.12,right=.985 if plt.rcParams["text.usetex"] else .965,bottom=.105,top=.985,hspace=.09,wspace=.34)
    destination=output/'fsr_helicity_polarized'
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
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if not CACHE.exists():
        raise FileNotFoundError(f"Bundled figure input is missing: {CACHE}")
    actual_hash = hashlib.sha256(CACHE.read_bytes()).hexdigest()
    if actual_hash != EXPECTED_CACHE_SHA256:
        raise ValueError("Saved figure inputs do not match their recorded checksum")
    use_tex = bool(shutil.which("pdflatex") and shutil.which("pdftoppm"))
    if not use_tex:
        raise RuntimeError("pdfLaTeX and pdftoppm are required to preserve the original style.")
    plt.switch_backend("pgf")
    plt.rcParams.update({'text.usetex':use_tex,'font.family':'serif','mathtext.fontset':'cm','font.size':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,
        'axes.linewidth':.7,'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
        'pgf.preamble':r'\usepackage{amsmath}'})
    with np.load(CACHE) as data:
        make_figure(data,args.output)
        audit = {
            "cache_sha256": actual_hash,
            "repository": "git@github.com:Pubasha/Polarized-Parton-Shower.git",
            "commit": "ee92f900f5e478d842d54a9b52fdd3cbe3551e48",
            "source_script": "Helicity_resolved_FSR/plot_radii.py",
            "source_cache": "Helicity_resolved_FSR/data/paper_radii/fsr_plot_inputs.npz",
            "change": "Standardize panel species labels and all x ticks to LaTeX mathematics. Use a consistent 9 pt panel font. No changes to data, errors, binning, normalization or curves.",
            "observable": "Helicity difference density per unit z, without a leading z factor",
            "plotted_arrays": {
                f"{initial}_{component}_R{radius:.1f}_{name}": {
                    "shape": list(data[f"{initial}_{component}_R{radius:.1f}_{name}"].shape),
                    "sha256": hashlib.sha256(np.ascontiguousarray(data[f"{initial}_{component}_R{radius:.1f}_{name}"]).tobytes()).hexdigest(),
                }
                for initial in ("u", "g") for component in ("sigma", "gluon")
                for radius in RADII for name in ("edges", "mean", "se", "weighted", "weighted_se", "analytic_x", "analytic_y")
            },
        }
    (args.output / "reproduction_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Wrote consolidated Figure 1 from unchanged saved numerical inputs.")


if __name__=="__main__":
    main()
