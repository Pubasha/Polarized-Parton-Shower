"""Threshold-targeted paired LO and original angular LL dijet estimates.

Independent hard pools define independent statistical blocks. A coefficient-one
Born control preserves the shower expectation while reducing sampling noise.
Full reconstructed jet vectors are retained for later event-level reanalysis.
Only the hard-event sampling allocation changes. Every populated stratum keeps
positive sampling probability with the existing exact inverse-allocation weight.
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
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(ROOT))
from dijet_observables import orientations
from dijet_observables import TargetedHardSampler as AllChannelHardSampler
from jet_clustering import antikt, cluster_born_event, shower_leaf_vectors
from ordering_fsr import OrderedFinalStateShower
from pdf_table_cache import load as load_pdf
from event_weights import CachedOrderingISR, cached_marginalized_spin_score
from dijet_observables import born_observables, select_dijet

MASS_EDGES = np.array([14., 18., 22., 27., 33., 41., 52., 68., 85.])
STRATA = [3., 4., 5., 6., 7., 8., 10., 12., 20., 35., 100.]
PROPOSAL = ROOT/'data/precision_proposal.json'
ALLOCATION = np.asarray(json.loads(PROPOSAL.read_text())['allocation'])
_PDF = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_for(seed, block, event, stream):
    return int(np.random.SeedSequence([seed, block, event, stream]).generate_state(1, dtype=np.uint64)[0])


def configuration(args):
    files = list(ROOT.glob('*.py')) + [PROPOSAL]
    config = dict(schema=1, variants=['LO', 'LO+LL'], ordering='angular',
        recoil='original leading-power map', blocks=args.blocks, events_per_block=args.events_per_block,
        candidates=max(4000, 40*args.events_per_block), seed=args.seed,
        sqrt_s=200., hard_ptmin=args.ptmin, jet_R=.6, zmin=.03, ktmin=0., isr_nz=96,
        mass_edges=MASS_EDGES.tolist(), strata_edges=[args.ptmin]+STRATA[1:],
        strata_fractions=(ALLOCATION/ALLOCATION.sum()).tolist(),
        sampling_design='Fixed pT allocation and positive rapidity-cell proposal trained on the complete independent targeted campaign. Exact inverse proposal weights. No adaptation to new outcomes.',
        selection='Two highest-pT jets within -0.8 <= eta <= 1.8, pT1 >= 8, pT2 >= 6, delta phi > 2pi/3',
        topologies=['east_barrel_endcap', 'west_barrel_endcap', 'endcap_endcap'],
        regions=[[-.8, 0.], [0., .8], [.8, 1.8]],
        histogram='Independent theory mass grid, not experimental systematic-box endpoints',
        pdf_cache_sha256=digest(args.pdf_cache),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
        control_coefficient=1., units='GeV^-2 per mass bin, integrated over each topology',
        estimator='Marginalized hidden helicities with paired dense Born control',
        orientation_copies=16, orientation_generators=[1, 3, 5, 7],
        orientation_groups='Two hard FSR roots about their axes, two ISR sister forests about beam axes',
        seed_layout='SeedSequence([seed,block,event,stream]), hard 0, beam 1, ISR 2/3, FSR 10+root',
        threshold_gap_fraction=1e-9, threshold_tolerance=1e-7)
    config['config_hash'] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return config


def initialize(cache):
    global _PDF
    _PDF = load_pdf(cache)


def histogram(topology, mass, weights, edges=MASS_EDGES):
    return np.array([np.histogram(np.asarray(mass)[np.asarray(topology) == t], edges,
        weights=np.asarray(weights)[np.asarray(topology) == t])[0] for t in range(3)])


def run_block(task):
    ib, config, directory = task
    begin = time.perf_counter()
    n = config['events_per_block']
    target = Path(directory)/f'block_{ib:05d}.npz'
    if target.exists():
        raise FileExistsError(target)
    hard_seed = seed_for(config['seed'], ib, 0, 0)
    hard = AllChannelHardSampler(_PDF, sqrts=200., ptmin=config['hard_ptmin'], ymax=1., seed=hard_seed)
    events, importance, norm = hard.sample_mixture(n, candidates=config['candidates'],
        strata_edges=config['strata_edges'], strata_fractions=config['strata_fractions'])
    kin = hard.last_candidate_kinematics
    ct, cm = born_observables(kin['pt'], kin['y3'], kin['y4'])
    # Event integrands, not the inclusive jet integrands which count jets twice.
    integrand = hard.last_candidate_integrand_by_beam
    lo_u = histogram(ct, cm, .5*(integrand['pp']+integrand['pm']))/config['candidates']
    lo_d = histogram(ct, cm, .5*(integrand['pp']-integrand['pm']))/config['candidates']
    topology = np.full((2, n), -1, dtype=np.int8)
    mass = np.full((2, n), np.nan)
    event_u, score = np.zeros(n), np.zeros(n)
    all_jets, jet_offsets = [], [0]
    born_vectors = np.zeros((n, 2, 4))
    hard_kinematics = np.zeros((n, 4))
    multiplicity = np.zeros((n, 2), dtype=np.int16)
    orbit_u = np.zeros((config['orientation_copies'], 3, len(MASS_EDGES)-1))
    orbit_d = np.zeros_like(orbit_u)
    cluster_seconds = np.zeros(config['orientation_copies'])
    orbit_topology = np.full((config['orientation_copies'], n), -1, dtype=np.int8)
    orbit_mass = np.full((config['orientation_copies'], n), np.nan)
    scale = norm['mixture_cross_section_arb']/n
    for ie, event in enumerate(events):
        wp, wm = float(importance['pp'][ie]), float(importance['pm'][ie])
        event_u[ie] = scale*.5*(wp+wm)
        h2 = 1 if np.random.default_rng(seed_for(config['seed'], ib, ie, 1)).random() < wp/(wp+wm) else -1
        histories, controllers = [], []
        for beam, (pid, helicity, x, H) in enumerate(
                ((event.pid1, event.h1, event.x1, 1), (event.pid2, event.h2, event.x2, h2))):
            isr = CachedOrderingISR(_PDF, ordering='angular',
                seed=seed_for(config['seed'], ib, ie, beam+2), beam_energy=100., nz=config['isr_nz'], eps=1e-5,
                threshold_gap_fraction=config['threshold_gap_fraction'],
                threshold_tolerance=config['threshold_tolerance'])
            histories.append(isr.shower_leg(pid, helicity, x, event.q, beam=beam+1, H=H))
            controllers.append(isr)
        score[ie] = cached_marginalized_spin_score(event, histories, _PDF, controllers)
        if ie == 0:
            explicit = cached_marginalized_spin_score(event, histories, _PDF, controllers, explicit_parity=True)
            if not np.isclose(explicit, score[ie], rtol=0., atol=3e-10):
                raise ValueError('Explicit helicity parity check failed')
        roots = [(event.pid3, event.h3, event.p3, event.q), (event.pid4, event.h4, event.p4, event.q)]
        for history in histories:
            for vertex in history['vertices']:
                vector = tuple(vertex['sister_p'])
                roots.append((vertex['sister_pid'], vertex['sister_h'], vector, min(vertex['q'], vector[0])))
        trees = []
        for ir, (pid, helicity, vector, qstart) in enumerate(roots):
            fsr = OrderedFinalStateShower(_PDF, ordering='angular', ktmin=0., zmin=.03,
                                         seed=seed_for(config['seed'], ib, ie, ir+10))
            trees.append(fsr.shower(pid, helicity, vector[0], qstart,
                                   root_label=f'root_{ir}', root_four_vector=vector))
        first_beam_end = 2+len(histories[0]['vertices'])
        groups = [np.asarray(shower_leaf_vectors(dict(fsr=part)), float).reshape(-1, 4)
                  for part in (trees[:1], trees[1:2], trees[2:first_beam_end], trees[first_beam_end:])]
        axes = [event.p3[1:], event.p4[1:], (0., 0., 1.), (0., 0., -1.)]
        orbit = orientations(groups, axes, config['orientation_copies'], config['orientation_generators'])
        for orientation in range(config['orientation_copies']):
            started = time.perf_counter()
            leaves = next(orbit)
            if orientation == 0:
                np.testing.assert_array_equal(leaves, np.asarray(shower_leaf_vectors(dict(fsr=trees))))
            rotated_jets = antikt(leaves, R=.6)
            selected = select_dijet(rotated_jets)
            cluster_seconds[orientation] += time.perf_counter()-started
            if orientation == 0:
                jets = rotated_jets
            if selected is not None:
                t, m = selected['topology'], selected['mass']
                orbit_topology[orientation, ie], orbit_mass[orientation, ie] = t, m
                j = int(np.searchsorted(MASS_EDGES, m, side='right')-1)
                if m == MASS_EDGES[-1]:
                    j = len(MASS_EDGES)-2
                if 0 <= j < len(MASS_EDGES)-1:
                    orbit_u[orientation, t, j] += event_u[ie]
                    orbit_d[orientation, t, j] += event_u[ie]*score[ie]
        all_jets.extend((j.E, j.px, j.py, j.pz) for j in jets)
        jet_offsets.append(len(all_jets))
        born_vectors[ie] = (event.p3, event.p4)
        hard_kinematics[ie] = (event.x1, event.x2, event.q, np.hypot(event.p3[1], event.p3[2]))
        for iv, selected_jets in enumerate((cluster_born_event(event, R=.6), jets)):
            selected = select_dijet(selected_jets)
            if selected is not None:
                topology[iv, ie], mass[iv, ie] = selected['topology'], selected['mass']
        multiplicity[ie] = (sum(len(h['vertices']) for h in histories),
                           sum(bool(p['daughters']) for t in trees for p in t['particles']))
        tail = [p for h in histories for p in h.get('proposals', []) if p.get('threshold_tail', False)]
        if any(max(p['gain_l1_relative_bound']) > 1.000001e-7 for p in tail):
            raise ValueError('Threshold-tail bound exceeded')
        if abs(score[ie]) > 1.+1e-12 or event_u[ie] <= 0:
            raise ValueError('Invalid weight or spin score')
    dweight = event_u*score
    original_raw_u, original_raw_d = histogram(topology[1], mass[1], event_u), histogram(topology[1], mass[1], dweight)
    # Verify event classifications exactly before comparing two summation orders.
    # np.histogram can subtract cumulative weighted sums for nonuniform bins.
    # Its absolute roundoff scales with the total weight, not the tiny bin value.
    np.testing.assert_array_equal(orbit_topology[0], topology[1])
    np.testing.assert_array_equal(orbit_mass[0], mass[1])
    identity_bounds = []
    identity_errors = []
    for actual, expected, weights in ((orbit_u[0], original_raw_u, event_u),
                                      (orbit_d[0], original_raw_d, dweight)):
        bound = 4*n*np.finfo(float).eps*np.abs(weights).sum()
        error = float(np.max(np.abs(actual-expected)))
        np.testing.assert_allclose(actual, expected, rtol=0., atol=bound)
        identity_bounds.append(float(bound))
        identity_errors.append(error)
    raw_u, raw_d = orbit_u.mean(0), orbit_d.mean(0)
    control_u, control_d = histogram(topology[0], mass[0], event_u), histogram(topology[0], mass[0], dweight)
    payload = dict(ps_u=lo_u+raw_u-control_u, ps_d=lo_d+raw_d-control_d,
        raw_u=raw_u, raw_d=raw_d, control_u=control_u, control_d=control_d, lo_u=lo_u, lo_d=lo_d,
        original_raw_u=original_raw_u, original_raw_d=original_raw_d,
        original_ps_u=lo_u+original_raw_u-control_u, original_ps_d=lo_d+original_raw_d-control_d,
        orbit_u=orbit_u, orbit_d=orbit_d, orbit_topology=orbit_topology, orbit_mass=orbit_mass,
        identity_roundoff_bounds=np.asarray(identity_bounds), identity_roundoff_errors=np.asarray(identity_errors),
        topology=topology, mass=mass, event_u=event_u, score=score,
        jets=np.asarray(all_jets).reshape(-1, 4), jet_offsets=np.asarray(jet_offsets),
        born_vectors=born_vectors, hard_kinematics=hard_kinematics, multiplicity=multiplicity,
        selected_strata=hard.last_selected_strata, stratum_counts=hard.last_strata_counts,
        selected_cells=hard.last_selected_cells, selected_tilts=hard.last_selected_tilts,
        hard_seed=np.asarray(hard_seed, dtype=np.uint64), config_hash=np.asarray(config['config_hash']),
        metadata=np.asarray(json.dumps(dict(block=ib, events=n, wall_seconds=time.perf_counter()-begin,
                                            config_hash=config['config_hash'],
                                            cluster_seconds=cluster_seconds.tolist()))))
    if not all(np.all(np.isfinite(payload[k])) for k in ('ps_u','ps_d','lo_u','lo_d','event_u','score','jets')):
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
    parser.add_argument('--seed', type=int, default=921128001)
    parser.add_argument('--ptmin', type=float, default=3.)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--block-start', type=int, default=0)
    parser.add_argument('--block-count', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.blocks < 2 or args.events_per_block < 32 or args.workers < 1 or not 1.5 <= args.ptmin <= 3.:
        parser.error('Invalid configuration')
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
