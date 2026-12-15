"""Complete-campaign paired block bootstrap and unsmoothed dijet figures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

KEYS = ('lo_u', 'lo_d', 'ps_u', 'ps_d', 'raw_u', 'raw_d', 'control_u', 'control_d')
TOPOLOGIES = ('EastBarrel-Endcap', 'WestBarrel-Endcap', 'Endcap-Endcap')
PB = 3.89379338e8


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def linearized(blocks):
    """Observable values and centered independent-block influence functions."""
    means = {k: v.mean(0) for k, v in blocks.items()}
    values, influence = {}, {}
    for name, prefix in [('lo_all', 'lo'), ('ps_all', 'ps'), ('raw_all', 'raw')]:
        u, d = prefix+'_u', prefix+'_d'
        values[name] = divide(means[d], means[u])
        influence[name] = divide(blocks[d]-values[name]*blocks[u], means[u])
    values['ratio'] = divide(values['ps_all'], values['lo_all'])
    influence['ratio'] = divide(influence['ps_all']-values['ratio']*influence['lo_all'], values['lo_all'])
    return values, influence


def load_blocks(directory):
    config = json.loads((directory / 'configuration.json').read_text())
    unhashed = {key: value for key, value in config.items() if key != 'config_hash'}
    actual_hash = hashlib.sha256(json.dumps(unhashed, sort_keys=True).encode()).hexdigest()
    if actual_hash != config['config_hash']:
        raise ValueError('Configuration hash is not self-consistent')
    root = Path(__file__).resolve().parent
    for relative, expected_hash in config['source_sha256'].items():
        source = (root/relative).resolve()
        if not source.is_relative_to(root) or hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'Source provenance mismatch: {relative}')
    cache = root/'data/pdf_cache_nnpdf361.npz'
    if hashlib.sha256(cache.read_bytes()).hexdigest() != config['pdf_cache_sha256']:
        raise ValueError('PDF cache provenance mismatch')
    edges = np.asarray(config['mass_edges'], float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError('Invalid mass edges')
    count = int(config['blocks'])
    expected = {f'block_{i:05d}.npz' for i in range(count)}
    actual = {p.name for p in directory.glob('block_*.npz')}
    if actual != expected:
        raise ValueError(f'Incomplete or unexpected block IDs: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    covered = []
    for path in sorted(directory.glob('group_*.json')):
        group = json.loads(path.read_text())
        if group.get('config_hash') != config['config_hash']:
            raise ValueError(f'Group configuration mismatch: {path.name}')
        ids = group['block_ids']
        if not ids or any(not isinstance(i, int) for i in ids):
            raise ValueError(f'Invalid group coverage: {path.name}')
        covered.extend(ids)
    if len(covered) != count or sorted(covered) != list(range(count)):
        raise ValueError('Group records must cover every block exactly once without overlap')
    arrays = {key: [] for key in KEYS}
    metadata = []
    for i in range(count):
        with np.load(directory / f'block_{i:05d}.npz', allow_pickle=False) as block:
            if str(block['config_hash'].item()) != config['config_hash']:
                raise ValueError(f'Configuration hash mismatch in block {i}')
            meta = json.loads(str(block['metadata'].item()))
            if int(meta.get('block', -1)) != i:
                raise ValueError(f'Metadata block ID mismatch in block {i}')
            if int(meta.get('events', -1)) != int(config['events_per_block']):
                raise ValueError(f'Event coverage mismatch in block {i}')
            if meta.get('config_hash') != config['config_hash']:
                raise ValueError(f'Metadata configuration mismatch in block {i}')
            for key in KEYS:
                values = np.asarray(block[key], float)
                if values.shape != (3, len(edges)-1) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid {key} in block {i}')
                arrays[key].append(values)
            metadata.append(meta)
    if count < 4:
        raise ValueError('At least four complete independent blocks are required')
    return config, {key: np.stack(value) for key, value in arrays.items()}, metadata



def summarize(config, blocks, replicates=4000, seed=872231):
    if replicates < 2000:
        raise ValueError('At least 2000 bootstrap replicates are required')
    n = len(blocks['lo_u'])
    rng = np.random.default_rng(seed)
    means = {key: value.mean(axis=0) for key, value in blocks.items()}
    # One independent resample of complete blocks per replicate preserves
    # all LO, shower, numerator, denominator, topology and bin correlations.
    draws = {key: np.empty((replicates,) + value.shape[1:]) for key, value in blocks.items()}
    for start in range(0, replicates, 100):
        counts = rng.multinomial(n, np.full(n, 1/n), size=min(100, replicates-start)).astype(float)
        for key, value in blocks.items():
            draws[key][start:start+len(counts)] = (counts @ value.reshape(n, -1)/n).reshape((len(counts),)+value.shape[1:])
    al = divide(means['lo_d'], means['lo_u'])
    ap = divide(means['ps_d'], means['ps_u'])
    bl = divide(draws['lo_d'], draws['lo_u'])
    bp = divide(draws['ps_d'], draws['ps_u'])
    lo_interval = np.nanpercentile(bl, [2.5, 97.5], axis=0)
    stable = (lo_interval[0] * lo_interval[1] > 0)
    stable &= np.isfinite(bl).all(axis=0) & np.isfinite(bp).all(axis=0)
    denominator_stability = {}
    for key in ('lo_u', 'ps_u'):
        ci = np.percentile(draws[key], [2.5, 97.5], axis=0)
        valid = (ci[0] > 0) & (means[key] > 0)
        stable &= valid
        denominator_stability[key] = dict(interval_95=ci.tolist(), positive_95=valid.tolist())
    ratio = np.where(stable, divide(ap, al), np.nan)
    br = np.where(stable[None], divide(bp, bl), np.nan)
    result = dict(lo_all=al, ps_all=ap, ratio=ratio, ratio_defined=stable)
    result['ps_minus_lo_all'] = ap-al
    for key, value in [('lo_all', bl), ('ps_all', bp), ('ratio', br), ('ps_minus_lo_all', bp-bl)]:
        # Undefined ratios remain NaN, without replacing them by zero or one.
        result[key+'_interval_95'] = np.nanpercentile(value, [2.5, 97.5], axis=0)
        result[key+'_standard_error'] = np.nanstd(value, axis=0, ddof=1)
    width = np.diff(config['mass_edges'])
    for key in KEYS:
        result[key+'_pb_per_GeV'] = means[key]*PB/width
        result[key+'_pb_per_GeV_standard_error'] = np.std(draws[key]*PB/width, axis=0, ddof=1)
        result[key+'_pb_per_GeV_interval_95'] = np.percentile(draws[key]*PB/width, [2.5, 97.5], axis=0)
    audits = dict(denominator_stability=denominator_stability)
    values, influence = linearized(blocks)
    half = n//2
    fv, fi = linearized({key: value[:half] for key, value in blocks.items()})
    sv, si = linearized({key: value[half:] for key, value in blocks.items()})
    audits['independent_halves'] = {}
    audits['delta_method_variance'] = {}
    for key, inf in influence.items():
        se = np.sqrt(fi[key].var(0, ddof=1)/half + si[key].var(0, ddof=1)/(n-half))
        difference = sv[key]-fv[key]
        fraction = divide(inf**2, (inf**2).sum(0))
        audits['independent_halves'][key] = dict(difference=difference.tolist(), standard_error=se.tolist(), significance=divide(difference, se).tolist())
        audits['delta_method_variance'][key] = dict(standard_error=(inf.std(0, ddof=1)/np.sqrt(n)).tolist(),
            maximum_single_block_fraction=np.nanmax(fraction, axis=0).tolist(),
            most_influential_block=np.argmax(np.nan_to_num(fraction, nan=-1), axis=0).tolist(),
            top_five_blocks_fraction=np.sort(fraction, axis=0)[-5:].sum(0).tolist())
    loo_lo = divide(n*means['lo_d']-blocks['lo_d'], n*means['lo_u']-blocks['lo_u'])
    loo_ps = divide(n*means['ps_d']-blocks['ps_d'], n*means['ps_u']-blocks['ps_u'])
    ratio_shift = np.where(stable, np.abs(divide(loo_ps, loo_lo)-ratio), np.nan)
    audits['ratio_leave_one_block_out'] = dict(maximum_shift=np.nanmax(ratio_shift, axis=0).tolist(),
        maximum_shift_over_bootstrap_se=divide(np.nanmax(ratio_shift, axis=0), result['ratio_standard_error']).tolist())
    for name, u, d in [('lo', 'lo_u', 'lo_d'), ('ps', 'ps_u', 'ps_d'), ('raw', 'raw_u', 'raw_d')]:
        half = n//2
        first = divide(blocks[d][:half].mean(0), blocks[u][:half].mean(0))
        second = divide(blocks[d][half:].mean(0), blocks[u][half:].mean(0))
        full = divide(means[d], means[u])
        loo = divide(n*means[d]-blocks[d], n*means[u]-blocks[u])
        influence = np.abs(loo-full)
        audits[name] = dict(first_half=first.tolist(), second_half=second.tolist(),
                            max_leave_one_block_out_shift=np.nanmax(influence, axis=0).tolist(),
                            most_influential_block=np.nanargmax(np.nan_to_num(influence, nan=-1), axis=0).tolist(),
                            largest_absolute_block_fraction=divide(np.max(np.abs(blocks[d]), axis=0), np.sum(np.abs(blocks[d]), axis=0)).tolist())
    audits['controlled_minus_raw'] = {}
    for suffix in ('u', 'd'):
        delta = blocks['ps_'+suffix]-blocks['raw_'+suffix]
        audits['controlled_minus_raw'][suffix] = dict(mean=delta.mean(0).tolist(), standard_error=(delta.std(0, ddof=1)/np.sqrt(n)).tolist())
    delta = values['ps_all']-values['raw_all']
    delta_draw = bp-divide(draws['raw_d'], draws['raw_u'])
    se = np.nanstd(delta_draw, axis=0, ddof=1)
    audits['controlled_minus_raw']['all'] = dict(mean=delta.tolist(), standard_error=se.tolist(),
        interval_95=np.nanpercentile(delta_draw, [2.5, 97.5], axis=0).tolist(), significance=divide(delta, se).tolist())
    return result, audits


def plot(config, result, output, data_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix',
                         'font.size': 11, 'axes.labelsize': 12, 'lines.linewidth': 1.7})
    edges = np.asarray(config['mass_edges'])
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex='col', gridspec_kw={'height_ratios': [2, 1]})
    eta_labels = (r'$-0.8<\eta_1<0,\ 0.8<\eta_2<1.8$',
                  r'$0<\eta_1<0.8,\ 0.8<\eta_2<1.8$',
                  r'$0.8<\eta_{1,2}<1.8$')
    for t, title in enumerate(TOPOLOGIES):
        ax, lower = axes[:, t]
        # Display the mass range containing the published data for each topology.
        # Every generated bin remains in the numerical output and diagnostics.
        shown_edges = edges[edges <= (68. if t < 2 else 52.)]
        nb = len(shown_edges)-1
        for key, label, color in [('lo_all', 'LO', 'C0'), ('ps_all', 'LO+LL', 'C1')]:
            ax.stairs(result[key][t, :nb], shown_edges, label=label, color=color, baseline=None)
            low = result[key][t, :nb]-result[key+'_standard_error'][t, :nb]
            high = result[key][t, :nb]+result[key+'_standard_error'][t, :nb]
            ax.fill_between(shown_edges, np.r_[low, low[-1]], np.r_[high, high[-1]], step='post', color=color, alpha=.2)
        data = json.loads((data_dir/f'hepdata_156055_v1_t{t+1}.json').read_text())
        for j, row in enumerate(data['values']):
            xlo, xhi = (float(row['x'][0][key]) for key in ('low', 'high'))
            y = float(row['y'][0]['value'])
            errors = {e['label']: float(e['symerror']) for e in row['y'][0]['errors']}
            ax.errorbar((xlo+xhi)/2, y, yerr=errors['stat'], color='black', fmt='o', ms=3, label='STAR 2015' if j == 0 else None)
            ax.add_patch(Rectangle((xlo, y-errors['sys']), xhi-xlo, 2*errors['sys'], facecolor='grey', alpha=.25, edgecolor='black', linewidth=.5))
        lower.stairs(result['ratio'][t, :nb], shown_edges, color='C1', baseline=None)
        low = result['ratio'][t, :nb]-result['ratio_standard_error'][t, :nb]
        high = result['ratio'][t, :nb]+result['ratio_standard_error'][t, :nb]
        lower.fill_between(shown_edges, np.r_[low, low[-1]], np.r_[high, high[-1]], step='post', color='C1', alpha=.2)
        lower.axhline(1, color='grey', lw=.7)
        # Explicit limits avoid version-dependent stairs autoscaling to zero.
        ratio_min, ratio_max = min(1., float(np.nanmin(low))), max(1., float(np.nanmax(high)))
        padding = max(.005, .08*(ratio_max-ratio_min))
        lower.set_ylim(ratio_min-padding, ratio_max+padding)
        ax.text(.04,.95,title,transform=ax.transAxes,va='top',fontsize=10)
        ax.axhline(0, color='grey', lw=.5)
        lower.set_xlabel(r'Parton-level $M_{jj}$ [GeV]')
        ax.legend(fontsize=8, loc='upper right' if t == 0 else 'upper left')
    axes[0, 0].set_ylabel(r'$A_{LL}$')
    axes[1, 0].set_ylabel(r'$A_{LL}^{\mathrm{LO+LL}}/A_{LL}^{\mathrm{LO}}$')
    sample_label = (f"{config['blocks']*config['events_per_block']:,} histories in {config['blocks']:,} independent blocks. "
                    f"{config.get('orientation_copies', 1)} correlated azimuthal orientations per history.")
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(output/f'dijet_all.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for t, title in enumerate(TOPOLOGIES):
        for row, suffix, label in [(0, 'u', r'$d\sigma/dM$ [pb/GeV]'), (1, 'd', r'$d\Delta\sigma/dM$ [pb/GeV]')]:
            ax = axes[row, t]
            for prefix, color in [('lo', 'C0'), ('ps', 'C1')]:
                key = f'{prefix}_{suffix}_pb_per_GeV'
                ax.stairs(result[key][t], edges, label='LO' if prefix == 'lo' else 'LO+LL', color=color, baseline=None)
                low = result[key][t]-result[key+'_standard_error'][t]
                high = result[key][t]+result[key+'_standard_error'][t]
                ax.fill_between(edges, np.r_[low, low[-1]], np.r_[high, high[-1]], step='post', color=color, alpha=.2)
            ax.set_ylabel(label)
            ax.legend()
            if row == 0:
                ax.text(.04,.95,title,transform=ax.transAxes,va='top')
            else:
                ax.set_xlabel('Dijet invariant mass [GeV]')

    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(output/'dijet_absolute_spectra.png', dpi=180)
    fig.savefig(output/'dijet_absolute_spectra.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--figure-output', type=Path, default=Path(__file__).resolve().parent/'output/pdf')
    parser.add_argument('--replicates', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=872231)
    args = parser.parse_args()
    config, blocks, metadata = load_blocks(args.run_dir)
    result, audits = summarize(config, blocks, args.replicates, args.seed)
    output = args.output or args.run_dir/'analysis'
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'dijet_summary.npz', **result, mass_edges=config['mass_edges'])
    report = dict(config_hash=config['config_hash'], complete_blocks=len(metadata), bootstrap_replicates=args.replicates,
                  bootstrap_seed=args.seed, intervals='Pointwise percentile 95 percent paired independent-block bootstrap',
                  normalization='Input block means integrated over topology and mass bin. Multiply by 3.89379338e8 and divide by mass bin width for pb/GeV.',
                  ratio_policy='Undefined if LO A_LL interval includes zero or either unpolarized denominator interval reaches zero.', audits=audits)
    report['analysis_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['data_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted((Path(__file__).resolve().parent/'data').glob('*.json'))}
    (output/'audit.json').write_text(json.dumps(report, indent=2, allow_nan=True)+'\n')
    args.figure_output.mkdir(parents=True, exist_ok=True)
    plot(config, result, args.figure_output, Path(__file__).resolve().parent/'data')
    print(f'Analyzed {len(metadata)} complete blocks. Results: {output}')


if __name__ == '__main__':
    main()
