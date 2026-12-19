"""Paired complete-block analysis of archived dijet imbalance measurements.

No event selection, binning, or sample size depends on the measured effect.
Absolute spectra use the saved physical normalization. The signed spectrum
is never normalized to its own signed integral.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

NB_PER_GEV2 = 389379.3721
NAMES = ['unpolarized', 'polarized', 'asymmetry', 'normalized_unpolarized',
         'unpolarized_normalized_polarized']


def transform(mean, widths):
    u, d = mean[..., 0, :, :-1], mean[..., 1, :, :-1]
    total = mean[..., 0, :, -1, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        values = np.stack([u / widths * NB_PER_GEV2, d / widths * NB_PER_GEV2,
                           d / u, u / total / widths, d / total / widths], axis=-3)
        ratios = values / values[..., :, :1, :]
    differences = values - values[..., :, :1, :]
    return np.stack([values, ratios, differences], axis=-4)


def jackknife(blocks, widths):
    n = len(blocks)
    total = blocks.sum(axis=0)
    estimate = transform(total / n, widths)
    leave_one = transform((total[None] - blocks) / (n - 1), widths)
    centered = leave_one - leave_one.mean(axis=0)
    se = np.sqrt((n - 1) / n * np.sum(centered ** 2, axis=0))
    influence = (n - 1) * (estimate - leave_one)
    influence -= influence.mean(axis=0)
    squares = influence ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        fractions = squares / squares.sum(axis=0)
        shifts = np.abs(leave_one - estimate) / se
    return estimate, se, np.nanmax(fractions, axis=0), np.argmax(squares, axis=0), np.nanmax(shifts, axis=0)


def safe_json(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, dict):
        return {key: safe_json(item) for key, item in value.items()}
    if isinstance(value, (np.ndarray, list, tuple)):
        return [safe_json(item) for item in value]
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def analyze(kind, directory, replicates=4000):
    path = directory / f'{kind}_blocks.npz'
    with np.load(path) as z:
        blocks, edges, variants = z['values'], z['edges'], z['variants'].tolist()
        counts, overflow, seeds = z['counts'], z['overflow_mean'], z['hard_seeds']
    n = len(blocks)
    assert n == (20992 if kind == 'ordering' else 65536)
    assert len(set(seeds.tolist())) == n
    widths = np.diff(edges)
    print(f'{kind}: jackknife on {n} independent hard pools', flush=True)
    central, jack_se, rare_fraction, rare_block, max_shift = jackknife(blocks, widths)
    splits = {}
    for split_name, a, b in [('contiguous', blocks[:n//2], blocks[n//2:]),
                              ('even_odd', blocks[::2], blocks[1::2])]:
        ca, sa, *_ = jackknife(a, widths)
        cb, sb, *_ = jackknife(b, widths)
        with np.errstate(divide='ignore', invalid='ignore'):
            pull = (ca - cb) / np.hypot(sa, sb)
        splits[split_name] = dict(first=ca, second=cb, first_se=sa, second_se=sb, pull=pull)
    quarter = []
    for part in np.array_split(blocks, 4):
        c, s, *_ = jackknife(part, widths)
        quarter.append(dict(central=c, se=s, blocks=len(part)))

    rng_seed = 6121901 if kind == 'ordering' else 6121902
    rng = np.random.default_rng(rng_seed)
    flat = blocks.reshape(n, -1)
    probabilities = np.full(n, 1. / n)
    samples = []
    print(f'{kind}: {replicates} paired bootstrap replicas', flush=True)
    for start in range(0, replicates, 32):
        size = min(32, replicates - start)
        draw = rng.multinomial(n, probabilities, size=size)
        mean = (draw @ flat / n).reshape(size, *blocks.shape[1:])
        samples.append(transform(mean, widths))
    replicas = np.concatenate(samples)
    boot_se = np.std(replicas, axis=0, ddof=1)
    quantiles = np.quantile(replicas, [.025, .16, .84, .975], axis=0)
    finite = np.isfinite(replicas).sum(axis=0)
    shown = edges[1:] <= 8.
    assert np.all(finite[..., shown] == replicates)
    with np.errstate(divide='ignore', invalid='ignore'):
        boot_jack_ratio = boot_se / jack_se
    mean = blocks.mean(axis=0)
    tail_fraction = 1. - mean[0, :, :-1][:, shown].sum(axis=-1) / mean[0, :, -1]
    summary = dict(kind=kind, blocks=n, events=n*128, variants=variants, edges=edges,
                   metric_axis=NAMES, comparison_axis=['value', 'ratio_to_reference', 'difference_from_reference'],
                   central=central, standard_error=boot_se, jackknife_standard_error=jack_se,
                   bootstrap_over_jackknife=boot_jack_ratio, bootstrap_replicates=replicates,
                   bootstrap_seed=rng_seed, quantiles=quantiles,
                   quantile_probabilities=[.025, .16, .84, .975], finite_bootstrap_counts=finite,
                   independent_halves=splits, independent_quarters=quarter,
                   maximum_block_variance_fraction=rare_fraction,
                   maximum_block_variance_id=rare_block, maximum_leave_one_shift_in_se=max_shift,
                   selected_counts=counts, overflow_mean=overflow,
                   fraction_above_display=tail_fraction, total_cross_sections=mean[:, :, -1]*NB_PER_GEV2,
                   estimator='Unmodified event-weight sums, with signed weight equal to unpolarized weight times the exact marginalized helicity score',
                   error_definition='Ordinary paired bootstrap of independent hard-event pools',
                   all_tails_retained=True, sample_trimmed=False,
                   block_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (directory / f'{kind}_analysis.json').write_text(json.dumps(safe_json(summary), indent=2, allow_nan=False) + '\n')
    np.savez_compressed(directory / f'{kind}_analysis.npz', central=central,
                        standard_error=boot_se, jackknife_standard_error=jack_se,
                        quantiles=quantiles, replicas=replicas, edges=edges,
                        variants=np.asarray(variants), metric_names=np.asarray(NAMES))
    for iv, variant in enumerate(variants):
        print(variant, 'A_LL', np.round(central[0, 2, iv, shown], 7),
              'SE', np.round(boot_se[0, 2, iv, shown], 7), flush=True)
    print(kind, 'A_LL ratios', np.round(central[1, 2, :, shown].T, 5), flush=True)
    print(kind, 'tail fractions', np.round(tail_fraction, 5), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['ordering', 'recoil'])
    parser.add_argument('--directory', type=Path, default=Path(__file__).parent / 'data')
    parser.add_argument('--replicates', type=int, default=4000)
    args = parser.parse_args()
    assert args.replicates >= 4000
    analyze(args.kind, args.directory, args.replicates)
