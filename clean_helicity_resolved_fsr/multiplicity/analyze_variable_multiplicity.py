"""Load production batches, estimate multiplicities, and draw the comparison."""
import argparse
import subprocess
import shutil
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logsumexp

def estimates(n, logw):
    """Count weighted events in each N bin, then divide by total weight.

    Errors use the fluctuations of w * (bin_indicator - probability).
    The same formula works for helicity-resolved events, whose weights are one.
    """
    weights = np.exp(logw - logw.max())  # A common rescaling cancels in ratios.
    total = weights.sum()
    probability = np.bincount(n, weights=weights) / total
    squared_weights = np.bincount(n, weights=weights**2, minlength=len(probability))
    sum_squared_weights = np.dot(weights, weights)
    variance = (squared_weights * (1 - 2 * probability)
                + probability**2 * sum_squared_weights) / total**2
    correction = len(weights) / (len(weights) - 1)
    mean = np.dot(weights, n) / total
    stats = {
        'mean': float(mean),
        'mean_error': float(np.sqrt(correction * np.sum((weights * (n - mean)) ** 2)) / total),
        'effective_events': float(total ** 2 / sum_squared_weights),
        'largest_event_fraction': float(weights.max() / total),
        'log_mean_weight': float(logsumexp(logw) - np.log(len(weights))),
        'max_log_weight': float(logw.max()),
        'events': len(weights),
    }
    error = np.sqrt(np.maximum(0, variance) * correction)
    return probability, error, stats


def draw_distribution(ax, probability, error, method, color):
    """Show unit-weight trees as steps and weighted trees as markers."""
    n = np.arange(len(probability))
    visible = probability > 0
    if method == 'fixed':
        ax.stairs(probability, np.arange(len(probability) + 1) - 0.5,
                  color=color, label='Helicity-resolved')
        ax.errorbar(n[visible], probability[visible], yerr=error[visible],
                    fmt='none', ecolor=color, elinewidth=0.5, alpha=0.6)
    else:
        ax.errorbar(n[visible], probability[visible], yerr=error[visible],
                    fmt='o', ms=3, mfc='none', color=color, label='Weighted')


def batch_diagnostics(stats, batches, kind):
    """Keep precision diagnostics separate from plotting."""
    low_precision = (stats['effective_events'] < 100
                     or stats['largest_event_fraction'] > 0.1)
    stats['batch_log_mean_weights'] = [
        float(logsumexp(b['log_W']) - np.log(len(b['log_W']))) for b in batches
    ]
    stats['batch_means'] = [
        estimates(b[kind + '_N'], b['log_W'])[2]['mean']
        if len(b['log_W']) > 1 else float(b[kind + '_N'][0])
        for b in batches
    ]
    # Equal-sized independent batches provide a second uncertainty estimate.
    sizes = [len(b['log_W']) for b in batches]
    enough = len(batches) >= 20 and len(set(sizes)) == 1
    if enough:
        means = np.asarray(stats['batch_means'])
        batch_error = float(means.std(ddof=1)/np.sqrt(len(means)))
        stats['batch_mean_error'] = batch_error
        ratio = batch_error/stats['mean_error'] if stats['mean_error'] > 0 else None
        stats['batch_to_event_error_ratio'] = ratio
        # Work with scaled mean weights to avoid overflow.
        logs = np.asarray(stats['batch_log_mean_weights'])
        scale = max(0., float(logs.max()))
        weights = np.exp(logs-scale)
        se = weights.std(ddof=1)/np.sqrt(len(weights))
        delta = weights.mean()-np.exp(-scale)
        pull = float(delta/se) if se > 0 else (0. if delta == 0 else None)
        stats['mean_weight_normalization_pull'] = pull
        stats['normalization_warning'] = pull is None or abs(pull) > 4
        unstable = ratio is None or not .5 <= ratio <= 2
        stats['precision_flag'] = ('LOW_EFFECTIVE_STATISTICS' if low_precision else
            'CHECK_BATCH_STABILITY' if unstable else 'NO_BATCH_WARNING')
    else:
        stats['precision_flag'] = 'INSUFFICIENT_EQUAL_BATCHES'
        stats['normalization_warning'] = abs(stats['log_mean_weight']) > .1

def load(directory):
    """Read complete batches and reject mixed runs or damaged files."""
    cfg = json.loads((directory / 'configuration.json').read_text())
    identity = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    groups = {}
    expected = set()
    for method in ('fixed', 'weighted'):
        for initial in (1, 0):
            chunks = []
            for i, start in enumerate(range(0, cfg['events'], cfg['batch_size'])):
                path = directory / 'batches' / f'{method}_{initial}_{i:05d}.npz'
                expected.add(path.name)
                n = min(cfg['batch_size'], cfg['events'] - start)
                with np.load(path, allow_pickle=False) as d:
                    meta = json.loads(str(d['metadata']))
                    seed = int(np.random.SeedSequence([cfg['seed'], int(method == 'weighted'), initial, i]).generate_state(1)[0])
                    if meta != dict(configuration=identity, method=method, initial=initial, index=i, n=n, seed=seed):
                        raise ValueError(f'Wrong batch identity: {path}')
                    arrays = {k: d[k].copy() for k in ('all_N', 'resolved_N', 'heavy_N', 'log_W', 'log_branching_W', 'log_survival_W')}
                    if any((a.shape != (n,) or not np.all(np.isfinite(a)) for a in arrays.values())):
                        raise ValueError(f'Invalid batch: {path}')
                    if not np.allclose(arrays['log_W'], arrays['log_branching_W'] + arrays['log_survival_W'], atol=1e-12):
                        raise ValueError('Event weight does not match its branching and survival factors')
                    if np.any(arrays['resolved_N'] > arrays['all_N']) or np.any(arrays['all_N'] < 1):
                        raise ValueError('Invalid counts')
                    if method == 'fixed' and np.any(arrays['log_W'] != 0):
                        raise ValueError('Fixed events must have unit weight')
                    chunks.append(arrays)
            groups[method, initial] = ({k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}, chunks)
    if {p.name for p in (directory / 'batches').glob('*.npz')} != expected:
        raise ValueError('Unexpected production batches')
    return (cfg, groups)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg, groups = load(args.directory)
    if args.output.exists():
        raise FileExistsError('Choose a fresh output directory')
    args.output.mkdir(parents=True)
    plt.switch_backend('pgf')
    plt.rcParams.update({'font.family': 'serif', 'font.size':12,'text.usetex':True,
        'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
        'pgf.preamble':r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}',
        'xtick.direction':'in','ytick.direction':'in'})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    report = {'configuration': cfg, 'results': []}
    saved = {}
    for ax, initial, label in zip(axes, (1, 0), ('u', 'g')):
        for method, color in [('fixed', '#126e82'), ('weighted', '#a93751')]:
            data, batches = groups[method, initial]
            for kind in ('resolved', 'all'):
                p, error, stats = estimates(data[kind + '_N'], data['log_W'])
                stats.update(method=method, initial=label, counting=kind)
                batch_diagnostics(stats, batches, kind)
                report['results'].append(stats)
                saved[f'{method}_{label}_{kind}_probability'] = p
                saved[f'{method}_{label}_{kind}_error'] = error
                if kind == 'resolved':
                    draw_distribution(ax, p, error, method, color)
            ax.set(xlabel='Resolved parton multiplicity $N$', ylabel='$P(N)$', yscale='linear')
        ax.text(0.95, 0.94, f'Initial ${label}$', transform=ax.transAxes,
                ha='right', va='top')
        ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 0.86))
        ax.tick_params(top=True, right=True)
        ax.grid(alpha=0.15)
    axes[0].text(0.95, 0.62,
        rf"$Q={cfg['q']:g}\,\mathrm{{GeV}}\;\rightarrow\;Q_0={cfg['q0']:g}\,\mathrm{{GeV}}$",
        transform=axes[0].transAxes, ha='right', fontsize=10)
    fig.tight_layout()
    destination=args.output/'multiplicity_variable'
    fig.savefig(destination.with_suffix('.pdf'))
    if shutil.which('pdftoppm'):
        subprocess.run(['pdftoppm','-singlefile','-png','-r','120',
                        str(destination.with_suffix('.pdf')), str(destination)],
                       check=True)
    else:
        fig.savefig(destination.with_suffix('.png'), dpi=150)
    plt.close(fig)
    report['zero_floor_unmixed_proposal'] = cfg['pair_floor'] == 0 and cfg.get('physical_mixture', 0) == 0
    report['uncertainty_note'] = 'Finite-sample self-normalized importance-sampling plug-in errors. The unmixed zero-floor pair proposal has a divergent local weight second moment; no calibrated Gaussian significance claim. Inspect independent batches and event-weight normalization.'
    report['scope'] = 'Resolved multiplicity in the threshold/frozen-heavy prescription; all_N also uses the implementation stopping rule at energy fraction <= zmin.'
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'spectra.npz', **saved)
    for row in report['results']:
        if row['counting'] == 'resolved':
            print(f"{row['initial']} {row['method']}: <N>={row['mean']:.5g}, "
                  f"estimated error={row['mean_error']:.3g}, ESS={row['effective_events']:.1f}, "
                  f"log(<W>)={row['log_mean_weight']:.3g}, {row['precision_flag']}")
    print(args.output / 'multiplicity_variable.pdf')
if __name__ == '__main__':
    main()
