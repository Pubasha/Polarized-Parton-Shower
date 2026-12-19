"""Replot the saved multiplicity values with manuscript-sized fonts and no grid."""
from pathlib import Path
import json
import numpy as np
from paper_plot_style import configure, save, WIDTH
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
configure()
values = np.load(root / 'provenance/multiplicity_spectra.npz')
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
fig.subplots_adjust(left=.095, right=.985, bottom=.20, top=.97, wspace=.29)
drawn = {}
for ax, initial in zip(axes, ('u', 'g')):
    for method, color in (('fixed', '#126e82'), ('weighted', '#a93751')):
        key = f'{method}_{initial}_resolved'
        p = values[key + '_probability']
        e = values[key + '_error']
        n = np.arange(len(p))
        visible = p > 0
        if method == 'fixed':
            ax.stairs(p, np.arange(len(p) + 1) - .5, color=color,
                      label='Helicity-resolved', lw=.85)
            ax.errorbar(n[visible], p[visible], yerr=e[visible], fmt='none',
                        ecolor=color, elinewidth=.35, alpha=.6)
        else:
            ax.errorbar(n[visible], p[visible], yerr=e[visible], fmt='o',
                        ms=1.8, mfc='none', mew=.5, color=color,
                        elinewidth=.5, label='Weighted')
        drawn[key] = dict(probability=p.tolist(), error=e.tolist())
    ax.set(xlabel=r'Resolved parton multiplicity $N$', ylabel=r'$P(N)$')
    ax.grid(False, which='both')
    ax.text(.96, .94, rf'Initial ${initial}$', transform=ax.transAxes,
            ha='right', va='top', fontsize=10)
    ax.legend(loc='upper right', bbox_to_anchor=(1, .85), fontsize=8,
              handlelength=1.6, handletextpad=.5)
axes[0].text(.97, .59, r'$Q=91.2\,\mathrm{GeV}\;\rightarrow\;Q_0=1\,\mathrm{GeV}$',
             transform=axes[0].transAxes, ha='right', fontsize=8)
(root / 'provenance/multiplicity_drawn_values.json').write_text(json.dumps(drawn))
save(fig, 'multiplicity_variable')
