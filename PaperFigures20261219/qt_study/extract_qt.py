"""Validate complete saved event samples and recover signed dijet histograms.

This reads existing production only. It never generates events or modifies
the source archives. Independent hard pools are the statistical units.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import io
import json
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_close(actual, expected, scale=None):
    absolute = 2e-14 if scale is None else 2e-12 * max(float(scale), 1e-16)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=absolute)


def extract(kind, root, output, workers=4):
    directory = root / ('data/generated/production' if kind == 'ordering' else 'data/production')
    config = json.loads((directory / 'configuration.json').read_text())
    unsigned = {k: v for k, v in config.items() if k != 'config_hash'}
    assert hashlib.sha256(json.dumps(unsigned, sort_keys=True).encode()).hexdigest() == config['config_hash']
    nblocks, n = config['blocks'], config['events_per_block']
    assert (nblocks, n) == ((20992, 128) if kind == 'ordering' else (65536, 128))
    edges = np.asarray(config['qt_edges'])
    nv = len(config['variants'])
    expected = [f'block_{i:05d}.npz' for i in range(nblocks)]
    assert sorted(p.name for p in directory.glob('block_*.npz')) == expected
    groups = sorted(directory.glob('group_*.json'))
    group_ids = []
    for path in groups:
        group = json.loads(path.read_text())
        assert group['config_hash'] == config['config_hash']
        group_ids.extend(group['block_ids'])
    assert sorted(group_ids) == list(range(nblocks))
    sources = {}
    for name, expected_hash in config['source_sha256'].items():
        path = root / name
        actual = sha(path) if path.exists() else None
        sources[name] = dict(recorded=expected_hash, current=actual, exact_match=actual == expected_hash)
        if kind == 'recoil' and name != 'analyze_results.py':
            assert actual == expected_hash, name
    cache = root / ('data/input/pdf_cache_nnpdf361.npz' if kind == 'ordering'
                    else config['pdf_cache_path'])
    assert sha(cache) == config['pdf_cache_sha256']
    for name in ('hard_process.py', 'hard_amplitudes.py', 'kernels.py', 'ordering_fsr.py'):
        assert sources[name]['exact_match'], name

    def one(ib):
        path = directory / expected[ib]
        raw = path.read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            meta = json.loads(str(z['metadata']))
            assert str(z['config_hash']) == config['config_hash'] == meta['config_hash']
            assert meta['block'] == ib and meta['events'] == n
            seed = int(z['hard_seed'])
            predicted = int(np.random.SeedSequence([config['seed'], ib, 0, 0]).generate_state(1, dtype=np.uint64)[0])
            assert seed == predicted
            if kind == 'ordering':
                scale = float(z['normalization'])
                assert np.isfinite(scale) and scale > 0
                weights = scale * z['hard_event_wu']
                score = z['spin_score']
                qt = z['diagnostics'][:, :, 0]
                saved_u, saved_d = scale * z['qt_u'], scale * z['qt_d']
                total_u, total_d = scale * z['dijet_u'], scale * z['dijet_d']
                eu, ed = z['event_qt_u'], z['event_qt_d']
                check_close(ed, eu * score[:, :, None], np.abs(eu).sum())
                check_close(scale * eu.sum(axis=1), saved_u, np.abs(saved_u).sum())
                check_close(scale * ed.sum(axis=1), saved_d, np.abs(saved_u).sum())
                conservation = 0.
            else:
                weights = z['event_u']
                score = np.broadcast_to(z['score'], (nv, n))
                qt = z['qt']
                saved_u, saved_d = z['qt_u'], None
                total_u, total_d = z['dijet_u'], None
                conservation = float(np.max(z['conservation'][:, :4]))
                assert conservation < 2e-8
            assert weights.shape == (n,) and qt.shape == score.shape == (nv, n)
            assert np.all(np.isfinite(weights)) and np.all(weights > 0)
            assert np.all(np.isfinite(score)) and np.max(np.abs(score)) <= 1 + 1e-12
            assert not np.any(np.isinf(qt)) and np.all(qt[np.isfinite(qt)] >= 0)
            row = np.zeros((2, nv, len(edges)))
            counts = np.zeros((nv, len(edges)), dtype=np.int64)
            outside = np.zeros((2, nv))
            for iv in range(nv):
                selected = np.isfinite(qt[iv])
                u, d = weights[selected], weights[selected] * score[iv, selected]
                q = qt[iv, selected]
                row[0, iv, :-1] = np.histogram(q, edges, weights=u)[0]
                row[1, iv, :-1] = np.histogram(q, edges, weights=d)[0]
                row[:, iv, -1] = [u.sum(), d.sum()]
                counts[iv, :-1] = np.histogram(q, edges)[0]
                counts[iv, -1] = len(q)
                overflow = q > edges[-1]
                outside[:, iv] = [u[overflow].sum(), d[overflow].sum()]
                check_close(row[:, iv, :-1].sum(axis=-1) + outside[:, iv], row[:, iv, -1], u.sum())
            check_close(row[0, :, :-1], saved_u, np.abs(saved_u).sum())
            check_close(row[0, :, -1], total_u, np.abs(total_u).sum())
            if saved_d is not None:
                check_close(row[1, :, :-1], saved_d, np.abs(saved_u).sum())
                check_close(row[1, :, -1], total_d, np.abs(total_u).sum())
            assert np.all(np.abs(row[1]) <= row[0] + 1e-12)
            return row, counts, outside, seed, conservation, hashlib.sha256(raw).hexdigest()

    print(f'{kind}: validating {nblocks} complete blocks', flush=True)
    rows, seeds, hashes = [], [], []
    counts = np.zeros((nv, len(edges)), dtype=np.int64)
    overflow = np.zeros((2, nv))
    max_conservation = 0.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ib, (row, number, extra, seed, conservation, digest) in enumerate(pool.map(one, range(nblocks))):
            rows.append(row)
            counts += number
            overflow += extra
            seeds.append(seed)
            hashes.append(digest)
            max_conservation = max(max_conservation, conservation)
            if (ib + 1) % 16384 == 0:
                print(f'{kind}: {ib + 1}/{nblocks} blocks verified', flush=True)
    assert len(set(seeds)) == nblocks
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f'{kind}_blocks.npz', values=np.asarray(rows), edges=edges,
                        counts=counts, overflow_mean=overflow/nblocks,
                        hard_seeds=np.asarray(seeds, dtype=np.uint64),
                        variants=np.asarray(config['variants']))
    record = dict(kind=kind, archive=str(directory), configuration=config,
                  blocks=nblocks, events=nblocks*n, complete_groups=len(groups),
                  source_hashes=sources, input_hash_verified=True,
                  exact_hard_seed_coverage=True, duplicate_hard_seeds=0,
                  event_histogram_reconstruction_verified=True,
                  all_tails_retained=True, maximum_conservation_error=max_conservation,
                  no_new_events=True, blocks_sha256=hashes,
                  extraction_script_sha256=sha(__file__))
    (output / f'{kind}_provenance.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'{kind}: complete sample saved', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=('ordering', 'recoil'))
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    extract(a.kind, a.root, a.output, a.workers)
