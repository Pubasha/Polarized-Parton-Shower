"""Replot the saved inclusive comparisons without repeating their analysis.

Each figure contains unpolarized, polarized and asymmetry columns, with
the original paired uncertainty bands and ratio panels. No sample is refit.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from paper_plot_style import configure, WIDTH, COLORS, series, save, grid
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
EDGES = np.array([8., 12., 16., 22., 30., 45.])
GEV2_TO_NB = 389379.3721
NAMES = ('denominator', 'numerator', 'ALL')
YLABELS = (r'$\mathrm{d}\sigma/\mathrm{d}p_T$ [nb/GeV]',
           r'$\mathrm{d}\Delta\sigma/\mathrm{d}p_T$ [nb/GeV]', r'$A_{LL}$')


def inputs(kind):
    if kind == 'ordering':
        path = ROOT / 'provenance/pubasha_spectra.npz'
        with np.load(path) as data:
            result = {name: dict(value=data[name], se=data[name + '_se'],
                                ratio=data[name + '_ratio'][1:],
                                ratio_se=data[name + '_ratio_se'][1:],
                                born=data[name + '_LO']) for name in NAMES}
    else:
        path = ROOT / 'provenance/recoil_summary.json'
        data = json.loads(path.read_text())
        assert not data['audit']['validation_only']
        np.testing.assert_array_equal(data['pt_edges'], EDGES)
        result = {}
        for name in NAMES:
            factor = 1. if name == 'ALL' else GEV2_TO_NB / np.diff(EDGES)
            values = np.asarray(data[name]['value'])
            errors = np.asarray(data[name]['se'])
            # Every reference bin passes the same support check as the old plots.
            assert np.all(np.abs(values[0]) > 3 * errors[0])
            result[name] = dict(value=values * factor, se=errors * factor,
                                ratio=np.asarray(data[name + '_ratio']['value'])[None],
                                ratio_se=np.asarray(data[name + '_ratio']['se'])[None])
    return result, path


def draw(kind):
    configure()
    data, source = inputs(kind)
    colors = ([COLORS['angular'], COLORS['kt'], COLORS['virtuality']]
              if kind == 'ordering' else [COLORS['angular'], COLORS['exact']])
    labels = (['Angular', r'$k_\perp$', 'Virtuality insp.']
              if kind == 'ordering' else ['Reference map', 'Exact recoil'])
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.28), sharex='col',
                             gridspec_kw={'height_ratios': [2.6, 1.], 'hspace': .08})
    for col, (name, ylabel) in enumerate(zip(NAMES, YLABELS)):
        top, bottom = axes[:, col]
        item = data[name]
        if 'born' in item:
            series(top, EDGES, item['born'], color='.35', label='Born', ls='--')
        for values, errors, color, label in zip(item['value'], item['se'], colors, labels):
            series(top, EDGES, values, errors, color, label)
        for values, errors, color in zip(item['ratio'], item['ratio_se'], colors[1:]):
            series(bottom, EDGES, values, errors, color)
        top.set_ylabel(ylabel, labelpad=2)
        bottom.set(xlabel=r'Jet $p_T$ [GeV]', ylabel='Ratio',
                   xlim=(8, 45), xticks=[10, 20, 30, 40])
        bottom.yaxis.labelpad = 2
        bottom.axhline(1., color='.4', ls=':', lw=.7)
        if name == 'ALL':
            top.set(ylim=(0, .045), yticks=[0, .02, .04])
            bottom.set(ylim=(.85, 1.15), yticks=[.9, 1., 1.1])
        else:
            assert np.all(item['value'] - item['se'] > 0)
            top.set_yscale('log')
            if kind == 'ordering' and name == 'denominator':
                top.set_ylim(top=1.5e4)
            if kind == 'ordering':
                bottom.set(ylim=(.72, 1.04), yticks=[.8, .9, 1.])
            else:
                low = min(1., float(np.min(item['ratio'] - item['ratio_se'])))
                high = max(1., float(np.max(item['ratio'] + item['ratio_se'])))
                pad = max(.01, .15 * (high - low))
                bottom.set_ylim(low - pad, high + pad)
        for ax in (top, bottom):
            grid(ax)
            ax.tick_params(axis='both', which='major', pad=2)
    axes[0, 0].legend(loc='upper right', fontsize=8., handlelength=1.5,
                      labelspacing=.18, borderaxespad=.35)
    fig.subplots_adjust(left=.085, right=.988, bottom=.14, top=.985, wspace=.56)
    fig.canvas.draw()
    # Test band visibility in data coordinates, independently of the rendering.
    for col, name in enumerate(NAMES):
        for ax, values, errors in ((axes[0, col], data[name]['value'], data[name]['se']),
                                  (axes[1, col], data[name]['ratio'], data[name]['ratio_se'])):
            low, high = ax.get_ylim()
            assert np.min(values - errors) >= low
            assert np.max(values + errors) <= high
    save(fig, 'inclusive_' + kind)
    record = dict(source=str(source.relative_to(ROOT)),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  columns=list(NAMES), all_uncertainty_bands_within_axes=True,
                  observables={name: {key: np.asarray(value).tolist()
                                     for key, value in item.items()}
                               for name, item in data.items()})
    (ROOT / 'provenance' / ('inclusive_' + kind + '_values.json')).write_text(
        json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    for kind in ('ordering', 'recoil'):
        draw(kind)
