"""Generate paired angular-history blocks for baseline and exact global recoil.

Every block owns an independent hard candidate pool. The dense Born control
has coefficient one and uses the same hard pool. All proposals and hidden
helicity sums are shared because the recoil map has full original support.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT
from hard_process import AllChannelHardSampler
from jet_clustering import antikt, cluster_born_event, shower_leaf_vectors
from ordering_fsr import OrderedFinalStateShower
from pdf_table_cache import load as load_pdf
from jet_observables import PT_EDGES, QT_EDGES, STRATA, jet_observables
from event_weights import CachedOrderingISR, cached_marginalized_spin_score
from recoil_maps import reconstruct

_PDF = None
FRACTIONS = [.203125, .2265625, .3359375, .171875, .0625]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_for(seed, block, event, stream):
    return int(np.random.SeedSequence([seed, block, event, stream]).generate_state(1, dtype=np.uint64)[0])


def config_hash(config):
    value = dict(config)
    value.pop('config_hash', None)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def configuration(args):
    files = list(SOURCE.glob('*.py'))
    config = dict(schema=1, variants=['baseline', 'exact_global_recoil'],
        blocks=args.blocks, events_per_block=args.events_per_block,
        candidates=max(1000, 20*args.events_per_block), seed=args.seed,
        sqrt_s=200., hard_ptmin=3., eta_max=1., jet_R=.6, zmin=.03, ktmin=0.,
        isr_nz=96, threshold_gap_fraction=1e-9, threshold_tolerance=1e-7,
        pt_edges=PT_EDGES.tolist(), qt_edges=QT_EDGES.tolist(), strata_edges=STRATA.tolist(),
        strata_fractions=FRACTIONS,
        pdf_cache_sha256=digest(args.pdf_cache),
        pdf_cache_path=(str(args.pdf_cache.resolve().relative_to(ROOT))
                        if args.pdf_cache.resolve().is_relative_to(ROOT) else str(args.pdf_cache.resolve())),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
        control_coefficient=1., units='GeV^-2, inclusive bins integrated over abs(eta)<1',
        reconstruction='ISR then FSR, decreasing angular scale within each stage',
        recoil_lorentz_map='Covariant equal-mass plane map, evaluated in stable difference form',
        evolution_labels='Frozen original angular energies and shower starts, including ISR sisters',
        estimator='Exact hidden-helicity marginalized posterior, dense paired Born control',
        veto_change=False, seed_bits=64,
        seed_layout='SeedSequence([root_seed,block,event,stream]), hard stream 0, beam 1, ISR 2 and 3, FSR root index plus 10')
    config['config_hash'] = config_hash(config)
    return config


def initialize(cache):
    global _PDF
    _PDF = load_pdf(cache)


def run_block(task):
    ib, config, directory = task
    begin = time.perf_counter()
    n = config['events_per_block']
    target = Path(directory)/f'block_{ib:05d}.npz'
    if target.exists():
        raise FileExistsError(target)
    hard_seed = seed_for(config['seed'], ib, 0, 0)
    hard = AllChannelHardSampler(_PDF, sqrts=200., ptmin=3., ymax=1., seed=hard_seed)
    events, importance, norm = hard.sample_mixture(n, candidates=config['candidates'],
        strata_edges=STRATA, strata_fractions=config['strata_fractions'])
    integrand = hard.last_candidate_born_jet_integrand_by_beam
    pt = hard.last_candidate_kinematics['pt']
    lo_u = np.histogram(pt, PT_EDGES, weights=.5*(integrand['pp']+integrand['pm']))[0]/config['candidates']
    lo_d = np.histogram(pt, PT_EDGES, weights=.5*(integrand['pp']-integrand['pm']))[0]/config['candidates']
    counts = np.zeros((2, n, len(PT_EDGES)-1), dtype=np.int16)
    born_counts = np.zeros((n, len(PT_EDGES)-1), dtype=np.int16)
    qt = np.full((2, n), np.nan)
    event_u, score = np.zeros(n), np.zeros(n)
    check = np.zeros((n, 9))
    diagnostics = np.zeros((n, 5))
    scale = norm['mixture_cross_section_arb']/n
    for ie, event in enumerate(events):
        wp, wm = float(importance['pp'][ie]), float(importance['pm'][ie])
        wu = .5*(wp+wm)
        event_u[ie] = scale*wu
        h2 = 1 if np.random.default_rng(seed_for(config['seed'], ib, ie, 1)).random() < wp/(wp+wm) else -1
        histories, controllers = [], []
        for beam, (pid, helicity, x, H) in enumerate(
                ((event.pid1, event.h1, event.x1, 1), (event.pid2, event.h2, event.x2, h2))):
            isr = CachedOrderingISR(_PDF, ordering='angular',
                seed=seed_for(config['seed'], ib, ie, beam+2), beam_energy=100., nz=96, eps=1e-5,
                threshold_gap_fraction=1e-9, threshold_tolerance=1e-7)
            histories.append(isr.shower_leg(pid, helicity, x, event.q, beam=beam+1, H=H))
            controllers.append(isr)
        score[ie] = cached_marginalized_spin_score(event, histories, _PDF, controllers)
        if ie == 0:
            explicit = cached_marginalized_spin_score(event, histories, _PDF, controllers, explicit_parity=True)
            if not np.isclose(explicit, score[ie], rtol=0., atol=3e-10):
                raise ValueError('Explicit helicity parity check failed')
        roots = [(event.pid3, event.h3, event.p3, event.q),
                 (event.pid4, event.h4, event.p4, event.q)]
        for history in histories:
            for v in history['vertices']:
                vector = tuple(v['sister_p'])
                roots.append((v['sister_pid'], v['sister_h'], vector, min(v['q'], vector[0])))
        trees = []
        for ir, (pid, helicity, vector, qstart) in enumerate(roots):
            fsr = OrderedFinalStateShower(_PDF, ordering='angular', ktmin=0., zmin=.03,
                                         seed=seed_for(config['seed'], ib, ie, ir+10))
            trees.append(fsr.shower(pid, helicity, vector[0], qstart,
                                   root_label=f'root_{ir}', root_four_vector=vector))
        baseline = np.asarray(shower_leaf_vectors(dict(fsr=trees)))
        exact, diagnostics[ie] = reconstruct(event, histories, trees)
        born_counts[ie] = jet_observables(cluster_born_event(event, R=.6))[0]
        for iv, leaves in enumerate((baseline, exact)):
            jets = antikt(leaves, R=.6)
            c, qvalue, _, _, _ = jet_observables(jets)
            counts[iv, ie], qt[iv, ie] = c, qvalue
        isr_n = sum(len(h['vertices']) for h in histories)
        fsr_n = sum(bool(p['daughters']) for t in trees for p in t['particles'])
        check[ie, :4] = baseline.sum(axis=0)
        check[ie, 4:8] = exact.sum(axis=0)
        check[ie, 8] = event.q
        tail = [p for h in histories for p in h['proposals'] if p.get('threshold_tail', False)]
        if any(max(p['gain_l1_relative_bound']) > 1.000001e-7 for p in tail):
            raise ValueError('Threshold-tail bound exceeded')
        if np.any(np.abs(score[ie]) > 1.+1e-12) or event_u[ie] <= 0:
            raise ValueError('Invalid weight or spin score')
    dweight = event_u*score
    raw_u = np.einsum('e,veb->vb', event_u, counts)
    raw_d = np.einsum('e,veb->vb', dweight, counts)
    control_u = event_u@born_counts
    control_d = dweight@born_counts
    ps_u = lo_u+raw_u-control_u
    ps_d = lo_d+raw_d-control_d
    qt_u = np.array([np.histogram(qt[iv, np.isfinite(qt[iv])], QT_EDGES,
                                weights=event_u[np.isfinite(qt[iv])])[0] for iv in range(2)])
    dijet_u = np.array([event_u[np.isfinite(row)].sum() for row in qt])
    qt_overflow = np.array([event_u[np.isfinite(row)&(row > QT_EDGES[-1])].sum() for row in qt])
    if not np.allclose(qt_u.sum(axis=1)+qt_overflow, dijet_u, rtol=1e-12, atol=1e-15):
        raise ValueError('Dijet histogram normalization mismatch')
    payload = dict(ps_u=ps_u, ps_d=ps_d, raw_u=raw_u, raw_d=raw_d, lo_u=lo_u, lo_d=lo_d,
        qt_u=qt_u, dijet_u=dijet_u, qt_overflow=qt_overflow,
        counts=counts, born_counts=born_counts, event_u=event_u, score=score, qt=qt,
        conservation=diagnostics, four_vectors=check,
        hard_seed=np.asarray(hard_seed, dtype=np.uint64), config_hash=np.asarray(config['config_hash']),
        metadata=np.asarray(json.dumps(dict(block=ib, events=n, wall_seconds=time.perf_counter()-begin,
                                            config_hash=config['config_hash']))))
    if not all(np.all(np.isfinite(payload[k])) for k in ('ps_u','ps_d','qt_u','event_u','score','conservation')):
        raise ValueError('Nonfinite block payload')
    with target.open('xb') as stream:
        np.savez_compressed(stream, **payload)
    return ib, time.perf_counter()-begin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pdf-cache', type=Path, default=SOURCE/'data/pdf_cache_nnpdf361.npz')
    parser.add_argument('--blocks', type=int, default=16384)
    parser.add_argument('--events-per-block', type=int, default=128)
    parser.add_argument('--seed', type=int, default=781007100)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--block-start', type=int, default=0)
    parser.add_argument('--block-count', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.blocks < 2 or args.events_per_block < 32 or args.workers < 1:
        parser.error('Invalid block size or workers')
    count = args.block_count if args.block_count is not None else args.blocks-args.block_start
    if args.block_start < 0 or count < 1 or args.block_start+count > args.blocks:
        parser.error('Invalid coverage')
    config = configuration(args)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'configuration.json'
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError('Configuration differs from frozen file')
    elif args.prepare_only:
        with path.open('x') as stream:
            json.dump(config, stream, indent=2)
    else:
        raise FileNotFoundError('Prepare configuration first')
    if args.prepare_only:
        print(config['config_hash'], flush=True)
        return
    ids = list(range(args.block_start, args.block_start+count))
    if any((args.output/f'block_{i:05d}.npz').exists() for i in ids):
        raise FileExistsError('Worker group overlaps existing output')
    tasks = [(i, config, str(args.output)) for i in ids]
    if args.workers == 1:
        initialize(args.pdf_cache)
        for block, seconds in map(run_block, tasks):
            print(f'Block {block} complete in {seconds:.1f} s', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.pdf_cache,)) as pool:
            for block, seconds in pool.map(run_block, tasks):
                print(f'Block {block} complete in {seconds:.1f} s', flush=True)
    with (args.output/f'group_{args.block_start:05d}_{count:05d}.json').open('x') as stream:
        json.dump(dict(block_ids=ids, config_hash=config['config_hash']), stream)


if __name__ == '__main__':
    main()
