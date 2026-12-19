"""Draw separate three-panel ordering and recoil figures from saved estimates.

The two angular references are independent samples of the same model.
No samples are pooled. Companion ratios use each study's paired reference.
"""
from pathlib import Path
import os
import subprocess
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.matplotlib_cache'))
import numpy as np
import matplotlib

os.environ['PATH'] = '/Library/TeX/texbin:/opt/homebrew/bin:' + os.environ.get('PATH', '')
matplotlib.use('pgf')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
                     'pgf.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}',
                     'font.family': 'serif', 'font.size': 10, 'axes.labelsize': 10,
                     'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'legend.fontsize': 8, 'legend.handlelength': 1.35,
                     'legend.labelspacing': .18, 'axes.linewidth': .7})
DATA = {kind: np.load(ROOT / 'data' / f'{kind}_analysis.npz') for kind in ('ordering', 'recoil')}
SERIES = [('ordering', 0, 'Angular', '#126E82', '-'),
          ('ordering', 1, r'$k_\perp$ ordering', '#D16A32', '-'),
          ('ordering', 2, 'Virtuality insp.', '#6B6F24', '-'),
          ('recoil', 0, 'Reference map', '#126E82', '-'),
          ('recoil', 1, 'Exact recoil', '#A93751', '-')]


def draw(ax, kind, iv, metric, comparison, label, color, style):
    z = DATA[kind]
    edges = z['edges'][:7]
    center = z['central'][comparison, metric, iv, :6]
    error = z['standard_error'][comparison, metric, iv, :6]
    ax.stairs(center, edges, baseline=None, color=color, linestyle=style,
              linewidth=1.15, label=label, zorder=3)
    ax.fill_between(edges, np.r_[center-error, (center-error)[-1]],
                    np.r_[center+error, (center+error)[-1]], step='post',
                    color=color, alpha=.13, linewidth=0, zorder=1)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)
    subprocess.run(['pdftoppm', '-singlefile', '-png', '-r', '180',
                    str(OUT / f'{name}.pdf'), str(OUT / name)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main():
    labels = [r'$d\sigma/dq_T$ [nb/GeV]', r'$d\Delta\sigma/dq_T$ [nb/GeV]', r'$A_{LL}$']
    for study in ('ordering', 'recoil'):
        fig, axes = plt.subplots(1, 3, figsize=(430.206/72.27, 2.65))
        for im, ax in enumerate(axes):
            for kind, iv, label, color, style in SERIES:
                if kind == study:
                    draw(ax, kind, iv, im, 0, label, color, style)
            ax.set_xlim(0, 8)
            ax.set_xticks([0, 2, 4, 6, 8])
            ax.set_xlabel(r'$q_T$ [GeV]')
            ax.set_ylabel(labels[im], labelpad=3)
            ax.tick_params(which='both', direction='in', top=True, right=True, pad=3)
            ax.grid(axis='y', linewidth=.45, alpha=.15)
            ax.set_ylim(bottom=0)
        axes[0].set_ylim(0, 280)
        axes[0].legend(loc='upper right', frameon=False, borderaxespad=.35)
        axes[1].set_ylim(0, 2.2)
        axes[2].set_ylim(0, .0165)
        axes[2].set_yticks([0, .005, .01, .015])
        fig.subplots_adjust(left=.085, right=.99, bottom=.19, top=.98, wspace=.55)
        save(fig, 'dijet_qt_' + study)

    # Supplementary ratios retain the pairing within each independent study.
    fig, axes = plt.subplots(1, 3, figsize=(430.206/72.27, 2.65))
    for im, ax in enumerate(axes):
        for kind, iv, label, color, style in SERIES:
            if iv:
                draw(ax, kind, iv, im, 1, label, color, style)
        ax.axhline(1, color='.4', linestyle=':', linewidth=.7)
        ax.set_xlim(0, 8)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel(r'$q_T$ [GeV]')
        ax.set_ylabel(['Unpolarized ratio', 'Polarized ratio', 'Asymmetry ratio'][im])
        ax.tick_params(which='both', direction='in', top=True, right=True)
        ax.grid(axis='y', linewidth=.45, alpha=.15)
    axes[0].legend(loc='lower right', frameon=False)
    fig.subplots_adjust(left=.085, right=.99, bottom=.19, top=.98, wspace=.55)
    save(fig, 'dijet_qt_paired_ratios')


if __name__ == '__main__':
    main()
