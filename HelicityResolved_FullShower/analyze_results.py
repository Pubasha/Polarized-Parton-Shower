#!/usr/bin/env python3
"""Validate production shards, calculate jet observables and make plots.

Run from this directory, for example:
  python3 analyze_results.py --input results/test --expected-shards 4 \
      --output results/test_plots

The output directory must be new.  See README.md for the complete workflow.

Production stores candidate Born sums plus mixture-scaled shower corrections.
Divide these by the NUMBER OF HARD CANDIDATES, not the mixture-weight sum,
to obtain absolute cross sections. A whole production batch is the independent
statistical unit; both beams and all Born/shower measurements stay paired.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
GEV2_TO_NB = 389379.3721
REGIONS = ('central', 'outer')
AXES = {'component': ['Born', 'hard_FSR_correction', 'ISR_addition'],
        'beam': ['++', '+-'], 'region': ['inclusive', 'central', 'outer']}
SHARD_NAME = re.compile(r'shard_(\d{7})\.npz')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def configuration_hash(configuration):
    encoded = json.dumps(configuration, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def rebin(values, fine, coarse):
    """Sum integrated yields; divide by bin widths only after combining."""
    fine, coarse = np.asarray(fine), np.asarray(coarse)
    for edges in (fine, coarse):
        if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise ValueError('Invalid bin edges')
    if (fine[0] != coarse[0] or fine[-1] != coarse[-1]
            or not np.all(np.isin(coarse, fine)) or values.shape[-1] != len(fine)-1):
        raise ValueError('Coarse bins must partition the complete fine axis')
    indices = np.searchsorted(fine, coarse)
    return np.stack([values[..., left:right].sum(-1)
                     for left, right in zip(indices[:-1], indices[1:])], axis=-1)


def load_population(path, expected, start=0):
    """Read either raw batch files or an existing v2 merged archive.

    Keep each batch separately for the jackknife. Saved configuration hashes
    identify the generating source; do not require today's files to be identical
    to an older run, and never silently combine different configurations.
    """
    path = Path(path)
    if expected < 2:
        raise ValueError('At least two independent batches are needed for errors')
    wanted = list(range(start, start + expected))
    records, blocks, seeds = [], [], []
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if SHARD_NAME.fullmatch(p.name))
        if [int(SHARD_NAME.fullmatch(p.name)[1]) for p in files] != wanted:
            raise ValueError(f'{path}: missing or unexpected batch IDs; expected {wanted[0]}..{wanted[-1]}')
        for index, filename in enumerate(files):
            with np.load(filename, allow_pickle=False) as data:
                meta = json.loads(str(data['metadata']))
                current = meta['configuration']
                if index == 0:
                    config = current
                    fine = data['fine_bin_edges_GeV'].copy()
                    coarse = data['coarse_bin_edges_GeV'].copy()
                if current != config or meta['configuration_sha256'] != configuration_hash(current):
                    raise ValueError('Mixed or damaged production configurations')
                if meta['schema_version'] != 2 or meta['axes'] != AXES or meta['shard_id'] != wanted[index]:
                    raise ValueError('Unexpected production schema or batch ID')
                for key, reference in [('fine_bin_edges_GeV', fine), ('coarse_bin_edges_GeV', coarse), ('regions', AXES['region'])]:
                    np.testing.assert_array_equal(data[key], reference)
                if meta['events'] != config['events_per_shard'] or meta['candidates'] != config['candidates_per_shard']:
                    raise ValueError('Inconsistent sample counts')
                balance = float(data['max_balance_residual'])
                mixture = float(data['candidate_mixture_sum'])
                if int(data['failure_count']) or not np.isfinite(balance) or balance > 5e-13:
                    raise ValueError('Production failure or beam-weight balance failure')
                if not np.isfinite(mixture) or mixture <= 0:
                    raise ValueError('Invalid mixture normalization')
                blocks.append(data['components'].copy())
                seeds.append(int(meta['seed']))
            records.append({'path': str(filename.resolve()), 'sha256': file_hash(filename)})
    else:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            config = meta['configuration']
            if (meta['schema_version'] != 2 or meta['axes'] != AXES
                    or meta['shard_ids'] != wanted or meta['shards'] != expected
                    or meta['configuration_sha256'] != configuration_hash(config)):
                raise ValueError('Merged archive schema, configuration or coverage mismatch')
            validation = meta['validation']
            if not all(validation.get(k) is True for k in ('finite_components', 'positive_normalization', 'zero_failures')):
                raise ValueError('Merged archive has failed production checks')
            fine = data['fine_bin_edges_GeV'].copy()
            coarse = data['coarse_bin_edges_GeV'].copy()
            np.testing.assert_array_equal(data['regions'], AXES['region'])
            blocks = data['shard_components'].copy()
            mixture = data['shard_mixture_sum']
            if mixture.shape != (expected,) or np.any(~np.isfinite(mixture)) or np.any(mixture <= 0):
                raise ValueError('Invalid merged normalization ledger')
            np.testing.assert_allclose(data['fine_components'], blocks.sum(0)/mixture.sum(), rtol=2e-13, atol=1e-15)
            ledger = meta['source_shards']
            if ([r['shard_id'] for r in ledger] != wanted
                    or any(r['candidates'] != config['candidates_per_shard'] or r['events'] != config['events_per_shard'] for r in ledger)):
                raise ValueError('Invalid merged batch ledger')
            seeds = [r['seed'] for r in ledger]
            records = [{'path': r['file'], 'sha256': r['sha256']} for r in ledger]
    blocks = np.asarray(blocks)
    if blocks.shape != (expected, 3, 2, 3, len(fine)-1) or not np.all(np.isfinite(blocks)):
        raise ValueError('Invalid batch contribution arrays')
    candidates = config['candidates_per_shard']
    if candidates <= 0 or int(candidates) != candidates or config['events_per_shard'] <= 0:
        raise ValueError('Invalid production sample size')
    for key, edges in [('fine_bin_edges_GeV', fine), ('coarse_bin_edges_GeV', coarse)]:
        np.testing.assert_array_equal(config[key], edges)
    if len(set(seeds)) != expected or len({r['sha256'] for r in records}) != expected:
        raise ValueError('Duplicate production batches or random seeds')
    # Keep central and outer acceptances. Their yields already count each jet.
    blocks = rebin(blocks, fine, coarse)[:, :, :, 1:3, :] / candidates
    return dict(blocks=blocks, edges=coarse, configuration=config, seeds=seeds,
                sources=records, input=str(path.resolve()))


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator != 0)


def observables(absolute):
    """Flatten spectra, A_LL and shower/Born ratios in a documented order."""
    asymmetry = divide(absolute[:, 0], absolute[:, 1])
    ratios = np.concatenate((divide(absolute[1], absolute[0]),
                             divide(asymmetry[1], asymmetry[0])[None]), axis=0)
    return np.concatenate((absolute.ravel(), asymmetry.ravel(), ratios.ravel()))


def absolute_spectra(integral, edges):
    beam_yields = np.stack((integral[0], integral.sum(axis=0)))  # Born, shower
    polarized = (beam_yields[:, 0] - beam_yields[:, 1]) / 2
    unpolarized = (beam_yields[:, 0] + beam_yields[:, 1]) / 2
    return np.stack((polarized, unpolarized), axis=1) * GEV2_TO_NB / np.diff(edges)


def summarize(absolute, replicate_groups):
    """Paired delete-one-batch errors, including numerator/denominator covariance."""
    point = observables(absolute)
    valid = np.isfinite(point)
    for group in replicate_groups:
        valid &= np.all(np.isfinite(group), axis=0)
    covariance = np.full((point.size, point.size), np.nan)
    finite_covariance = np.zeros((valid.sum(), valid.sum()))
    for group in replicate_groups:
        residuals = group[:, valid] - group[:, valid].mean(axis=0)
        finite_covariance += (len(group)-1)/len(group) * residuals.T @ residuals
    covariance[np.ix_(valid, valid)] = finite_covariance
    error = np.sqrt(np.maximum(np.diag(covariance), 0))
    bins = absolute.shape[-1]
    sizes = (absolute.size, 4*bins, 6*bins)
    result = {'covariance': covariance, 'valid_covariance_columns': valid}
    offset = 0
    for name, shape, size in zip(('absolute', 'asymmetry', 'shower_over_born'),
                                 (absolute.shape, (2, 2, bins), (3, 2, bins)), sizes):
        result[name] = point[offset:offset+size].reshape(shape)
        result[name+'_SE'] = error[offset:offset+size].reshape(shape)
        offset += size
    return result


def analyze(populations):
    """Combine independent populations with fixed total-candidate weights."""
    edges = populations[0]['edges']
    configurations = [{k: v for k, v in p['configuration'].items()
                       if k not in ('events_per_shard', 'candidates_per_shard')} for p in populations]
    if any(c != configurations[0] for c in configurations[1:]):
        raise ValueError('Different physical or estimator configurations cannot be combined')
    seeds = [s for p in populations for s in p['seeds']]
    hashes = [r['sha256'] for p in populations for r in p['sources']]
    if len(set(seeds)) != len(seeds) or len(set(hashes)) != len(hashes):
        raise ValueError('Overlapping input populations')
    for p in populations:
        np.testing.assert_array_equal(p['edges'], edges)
    counts = np.array([len(p['blocks'])*p['configuration']['candidates_per_shard'] for p in populations], float)
    weights = counts / counts.sum()
    means = [p['blocks'].mean(0) for p in populations]
    integral = sum(w*mean for w, mean in zip(weights, means))
    replicate_groups = []
    for weight, mean, population in zip(weights, means, populations):
        blocks = population['blocks']
        leave_one_out = (blocks.sum(0)[None]-blocks)/(len(blocks)-1)
        replicate_groups.append(np.array([observables(absolute_spectra(
            integral + weight*(remaining-mean), edges)) for remaining in leave_one_out]))
    return summarize(absolute_spectra(integral, edges), replicate_groups), replicate_groups


def load_saved_spectra(report_path):
    """Replot the retained paper result, including its saved paired replicates.

    This is reproduction of an old calculation, not a new clean-shower run.
    """
    report = json.loads(report_path.read_text())
    covariance_path = report_path.with_suffix('.covariance.npz')
    if file_hash(covariance_path) != report['covariance_artifact']['sha256']:
        raise ValueError('Saved covariance does not match the report')
    with np.load(covariance_path, allow_pickle=False) as data:
        absolute = data['absolute_spectra'].copy()
        edges = data['coarse_bin_edges_GeV'].copy()
        np.testing.assert_allclose(absolute, report['results']['absolute'])
        keys = sorted(k for k in data.files if re.fullmatch(r'population_\d+_delete_one_vectors', k))
        if not keys or any(len(data[k]) < 2 for k in keys):
            raise ValueError('Missing independent-batch replicates')
        groups = [np.array([observables(row[:absolute.size].reshape(absolute.shape))
                            for row in data[key]]) for key in keys]
    return summarize(absolute, groups), groups, edges, report


def compare_reference(result, populations, reference_path):
    """Compare independent simulations; report differences, not an automatic pass.

    A few two-standard-error differences across many correlated bins are not
    evidence of a bug. Physics agreement requires reviewing the patterns and
    the numerical settings as well as these descriptive per-bin pulls.
    """
    reference, _, edges, report = load_saved_spectra(reference_path)
    np.testing.assert_array_equal(edges, populations[0]['edges'])
    old = report['configuration']
    keys = ('boundary_sha256', 'pdf_grid', 'isr_nz', 'sqrt_s_GeV',
            'hard_ptmin_GeV', 'jet_ptmin_GeV', 'jet_radius', 'fsr_zmin',
            'isr_epsilon', 'kinematics', 'hard_channels', 'azimuth_samples',
            'strata_allocation', 'isr_mark_law', 'isr_mark_measure',
            'isr_mark_interpolation', 'fine_bin_edges_GeV', 'coarse_bin_edges_GeV')
    for population in populations:
        different = [key for key in keys if population['configuration'].get(key) != old.get(key)]
        if different:
            raise ValueError('Reference comparison settings differ: '+', '.join(different))
    seed_plan = report.get('seed_plan')
    if seed_plan is None:
        raise ValueError('Reference seed plan is required to check independent samples')
    old_seeds = {seed_plan['base']+seed_plan['stride']*i
                 for i in range(seed_plan['first'], seed_plan['last']+1)}
    if any(old_seeds.intersection(p['seeds']) for p in populations):
        raise ValueError('New and reference samples share seeds; independent-error comparison is inappropriate')
    comparisons = {}
    for name in ('absolute', 'asymmetry', 'shower_over_born'):
        difference = result[name]-reference[name]
        error = np.hypot(result[name+'_SE'], reference[name+'_SE'])
        comparisons[name] = {'new_minus_previous': difference, 'independent_difference_SE': error,
                             'difference_over_SE': divide(difference, error)}
    return reference, {'reference_report_sha256': file_hash(reference_path),
                       'settings_checked': list(keys), 'independent_seed_plans': True,
                       'interpretation': 'Descriptive binwise differences with independent Monte Carlo errors; no automatic physics-validation pass/fail.',
                       'comparisons': comparisons}


def render(result, edges, output, star_directory, xmax, reference=None, tex=False):
    import matplotlib
    matplotlib.use('pgf' if tex else 'Agg')
    if tex:
        import shutil
        import subprocess
        for program in ('pdflatex', 'pdftoppm'):
            if shutil.which(program) is None:
                raise RuntimeError(f'--tex requires {program} on PATH')
        matplotlib.rcParams.update({
            'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
            'pgf.preamble': r'\usepackage{amsmath}',
        })
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                         'font.size': 9, 'axes.labelsize': 10,
                         'legend.fontsize': 8, 'axes.linewidth': .7,
                         'lines.linewidth': 1.25, 'pdf.fonttype': 42})
    n = int(np.count_nonzero(edges[1:] <= xmax))
    if n == 0:
        raise ValueError('No complete bins below the requested display limit')
    display_edges = edges[:n+1]
    star_sources = []
    for quantity, filename in enumerate(('polarized', 'unpolarized', 'asymmetry')):
        fig, axes = plt.subplots(2, 2, figsize=(430.206/72.27, 3.5),
                                 sharex='col', sharey='row',
                                 gridspec_kw={'height_ratios': (2.6, 1), 'hspace': .06})
        for region in range(2):
            upper, lower = axes[:, region]
            values = result['asymmetry'][:, region] if quantity == 2 else result['absolute'][:, quantity, region]
            errors = result['asymmetry_SE'][:, region] if quantity == 2 else result['absolute_SE'][:, quantity, region]
            centers = 0.5*(display_edges[:-1]+display_edges[1:])
            if quantity != 2:
                positive = np.all(values[:, :n]-errors[:, :n] > 0)
                upper.set_yscale('log' if positive else 'symlog', **({} if positive else {'linthresh': .01}))
            for order, label, color, style in ((0, 'Born', '#0072B2', '--'), (1, 'Shower', '#D55E00', '-')):
                y, error = values[order, :n], errors[order, :n]
                if quantity == 2:
                    # A_LL is a binwise estimate.  For the manuscript, show
                    # those estimates at bin centers and connect them only as
                    # a visual guide; this does not interpolate the physics.
                    upper.plot(centers, y, color=color, linestyle=style, label=label)
                    # Keep the upper panel readable by displaying the shower
                    # uncertainty, as in the manuscript figure.  Born errors
                    # remain present in the saved numerical results.
                    if order == 1:
                        upper.fill_between(centers, y-error, y+error,
                                           color=color, alpha=.18, linewidth=0)
                else:
                    upper.stairs(y, display_edges, baseline=None, color=color,
                                 linestyle=style, label=label)
                    upper.fill_between(display_edges, np.r_[y-error, (y-error)[-1]],
                                       np.r_[y+error, (y+error)[-1]], step='post',
                                       color=color, alpha=.18)
            if reference is not None:
                previous = reference['asymmetry'][1, region, :n] if quantity == 2 else reference['absolute'][1, quantity, region, :n]
                previous_error = reference['asymmetry_SE'][1, region, :n] if quantity == 2 else reference['absolute_SE'][1, quantity, region, :n]
                upper.stairs(previous, display_edges, baseline=None, color='#009E73',
                             linestyle=':', linewidth=1.6, label='Previous shower')
                upper.fill_between(display_edges, np.r_[previous-previous_error, (previous-previous_error)[-1]],
                                   np.r_[previous+previous_error, (previous+previous_error)[-1]],
                                   step='post', color='#009E73', alpha=.1)
                previous_ratio = reference['shower_over_born'][quantity, region, :n]
                lower.stairs(previous_ratio, display_edges, baseline=None, color='#009E73', linestyle=':')
            if quantity == 2 and star_directory is not None:
                for year, marker, color in (('2009', 'o', '#8064c5'), ('2015', 's', 'black')):
                    path = star_directory / f'star_{year}_inclusive_jet_{REGIONS[region]}.csv'
                    # Retain provenance, including the digitized nature of 2009 points.
                    comments = [line for line in path.read_text().splitlines() if line.startswith('#')]
                    star_sources.append({'path': str(path.resolve()), 'sha256': file_hash(path), 'notes': comments})
                    from io import StringIO
                    csv = '\n'.join(line for line in path.read_text().splitlines() if not line.startswith('#'))
                    data = np.genfromtxt(StringIO(csv), delimiter=',', names=True)
                    upper.errorbar(data['pt_GeV'], data['ALL'], xerr=data['pt_syst_GeV'],
                                   yerr=np.hypot(data['stat'], data['syst']), fmt=marker,
                                   color=color, mfc='white' if year == '2009' else color,
                                   ms=4, capsize=2, label='STAR '+year)
            ratio = result['shower_over_born'][quantity, region, :n]
            error = result['shower_over_born_SE'][quantity, region, :n]
            if quantity == 2:
                lower.plot(centers, ratio, color='#D55E00')
                lower.fill_between(centers, ratio-error, ratio+error,
                                   color='#D55E00', alpha=.18, linewidth=0)
            else:
                lower.stairs(ratio, display_edges, baseline=None, color='#D55E00')
                lower.fill_between(display_edges, np.r_[ratio-error, (ratio-error)[-1]],
                                   np.r_[ratio+error, (ratio+error)[-1]], step='post',
                                   color='#D55E00', alpha=.18)
            lower.axhline(1, color='0.4', linewidth=.8)
            upper.text(.97, .96, r'$|\eta|<0.5$' if region == 0 else r'$0.5\leq|\eta|<1$',
                       transform=upper.transAxes, ha='right', va='top')
            if region == 0:
                upper.legend(loc='upper left' if quantity == 2 else 'lower left', frameon=False)
            upper.margins(y=.25)
            lower.set_xlabel(r'Jet $p_T$ [GeV]')
            if region == 0:
                upper.set_ylabel((r'$d\Delta\sigma/dp_T$ [nb/GeV]', r'$d\sigma/dp_T$ [nb/GeV]', r'$A_{LL}$')[quantity])
                lower.set_ylabel('Shower / Born')
            for axis in (upper, lower):
                axis.grid(axis='y', alpha=.15, linewidth=.45)
                axis.tick_params(direction='in', top=True, right=True)
                axis.set_xlim(display_edges[0], display_edges[-1])
        if quantity == 2:
            for upper in axes[0]:
                upper.set_ylim(-.034, .085)
                upper.axhline(0, color='.35', ls='--', lw=.85)
        fig.subplots_adjust(left=.13, right=.985, bottom=.14, top=.98, wspace=.08)
        fig.savefig(output / f'{filename}.pdf')
        if tex:
            subprocess.run(['pdftoppm', '-singlefile', '-png', '-r', '220',
                            str(output / f'{filename}.pdf'), str(output / filename)], check=True)
        else:
            fig.savefig(output / f'{filename}.png', dpi=220)
        plt.close(fig)
    return star_sources


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--input', type=Path, action='append', help='Raw batch directory or merged v2 NPZ; repeat for independent populations')
    mode.add_argument('--saved-spectra', type=Path, help='Historical spectrum JSON with its adjacent covariance NPZ')
    parser.add_argument('--expected-shards', type=int, action='append', help='Planned batch count for each --input')
    parser.add_argument('--shard-start', type=int, action='append', help='First planned ID for each input; default zero')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--star-data-dir', type=Path, default=HERE/'data')
    parser.add_argument('--no-star', action='store_true')
    parser.add_argument('--tex', action='store_true', help='Use pdfLaTeX Computer Modern fonts; requires pdflatex and pdftoppm')
    parser.add_argument('--reference', type=Path, help='Previous spectrum JSON with paired covariance and seed plan; overlay and compare independent samples')
    parser.add_argument('--xmax', type=float, default=38., help='Largest complete bin shown; all bins remain in saved results')
    args = parser.parse_args()
    if args.reference and not args.input:
        parser.error('--reference is for comparing new production --input with previous results')
    if args.output.exists():
        raise FileExistsError('Choose a new output directory; existing results are preserved')
    if args.input:
        starts = args.shard_start or [0]*len(args.input)
        if args.expected_shards is None or not len(args.input) == len(args.expected_shards) == len(starts):
            parser.error('Supply one --expected-shards (and, if used, --shard-start) per input')
        populations = [load_population(p, n, s) for p, n, s in zip(args.input, args.expected_shards, starts)]
        result, replicates = analyze(populations)
        edges = populations[0]['edges']
        inputs = [{k: v for k, v in p.items() if k not in ('blocks', 'edges')} for p in populations]
        mode_label = 'analysis of production batches'
    else:
        if args.expected_shards or args.shard_start:
            parser.error('Batch coverage options apply only to --input')
        result, replicates, edges, old_report = load_saved_spectra(args.saved_spectra)
        inputs = {'saved_report': str(args.saved_spectra.resolve()), 'sha256': file_hash(args.saved_spectra),
                  'original_populations': old_report['input_populations']}
        mode_label = 'reproduction of saved historical spectra'
    reference, comparison = (None, None)
    if args.reference:
        reference, comparison = compare_reference(result, populations, args.reference)
    star_directory = None if args.no_star else args.star_data_dir
    if star_directory is not None:
        for year in ('2009', '2015'):
            for region in REGIONS:
                if not (star_directory/f'star_{year}_inclusive_jet_{region}.csv').is_file():
                    raise FileNotFoundError('STAR tables missing; supply --star-data-dir or --no-star')
    if not np.isfinite(args.xmax) or not np.any(edges[1:] <= args.xmax):
        parser.error('--xmax must include at least one complete bin')
    args.output.mkdir(parents=True)
    star_sources = render(result, edges, args.output, star_directory, args.xmax, reference, tex=args.tex)
    if comparison is not None:
        (args.output/'comparison.json').write_text(json.dumps(json_safe(comparison), indent=2, allow_nan=False)+'\n')
    np.savez_compressed(args.output/'spectra.npz', bin_edges_GeV=edges, **result,
                        **{f'population_{i}_delete_one_vectors': a for i, a in enumerate(replicates)})
    report = {'mode': mode_label, 'inputs': inputs, 'source_sha256': file_hash(__file__),
              'bin_edges_GeV': edges, 'orders': ['Born', 'Shower'], 'quantities': ['polarized', 'unpolarized'],
              'regions': REGIONS, 'ratio_order': ['polarized', 'unpolarized', 'asymmetry'],
              'normalization': 'Sum of raw components divided by total hard-candidate count; half sum/difference of beams; GeV^-2 to nb; divide by pT bin width. Acceptance integrated.',
              'uncertainty': 'Paired delete-one-independent-batch jackknife; fixed population candidate-count weights. Monte Carlo errors only.',
              'covariance_order': 'Flattened absolute(order,quantity,region,bin), asymmetry(order,region,bin), shower_over_born(quantity,region,bin).',
              'undefined_covariance_columns': np.flatnonzero(~result['valid_covariance_columns']),
              'star_sources': star_sources, 'star_errors': 'Pointwise statistical and systematic errors in quadrature; global luminosity and polarization-scale uncertainties excluded.',
              'results': {k: v for k, v in result.items() if k != 'covariance'}}
    (args.output/'report.json').write_text(json.dumps(json_safe(report), indent=2, allow_nan=False)+'\n')
    print(f'Wrote polarized, unpolarized and A_LL plots and data to {args.output}')
    invalid = np.count_nonzero(~result['valid_covariance_columns'])
    if invalid:
        print(f'{invalid} covariance columns are undefined (for example, an empty Born bin); retained as NaN/null, not assigned zero error.')


if __name__ == '__main__':
    main()
