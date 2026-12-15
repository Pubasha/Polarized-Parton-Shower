"""Generate targeted-stratum precision blocks with exact spin scores.

The shower and hard-process physics remain in the frozen source modules. A
prepared configuration is immutable across disjoint worker groups.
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

from hard_process import AllChannelHardSampler
from jet_clustering import cluster_born_event, cluster_shower_event
from ordering_fsr import OrderedFinalStateShower
from pdf_table_cache import load as load_pdf
from event_weights import CachedOrderingISR, cached_marginalized_spin_score
VARIANTS = ('angular', 'kt', 'matter')
PT_EDGES = np.array([8.,12.,16.,22.,30.,45.])
QT_EDGES = np.array([0.,.5,1.,2.,3.,5.,8.,12.,20.,40.,200.])
STRATA = np.array([3.,8.,12.,20.,35.,100.])
def posterior_spin_score(wpp, wpm, proposal, log_opposite):
    """Posterior beam score for the full augmented ISR proposal history."""
    if wpp < 0 or wpm < 0 or wpp+wpm <= 0 or proposal not in (-1, 1):
        raise ValueError('Invalid beam mixture')
    if np.isnan(log_opposite):
        raise ValueError('NaN augmented-history likelihood ratio')
    if wpp == 0:
        return -1.
    if wpm == 0:
        return 1.
    logodds = np.log(wpp)-np.log(wpm)-proposal*log_opposite
    return float(np.tanh(.5*logodds))

def jet_observables(jets):
    """Return inclusive counts and one dijet value, including all qT tails."""
    accepted = sorted((j for j in jets if abs(j.eta) < 1. and j.pt >= 8.),
                      key=lambda j: j.pt, reverse=True)
    pt = np.histogram([j.pt for j in accepted], PT_EDGES)[0].astype(float)
    qt, acoplanarity = np.nan, np.nan
    if len(accepted) >= 2 and accepted[0].pt > 12. and accepted[1].pt > 8.:
        first, second = accepted[:2]
        qt = float(np.hypot(first.px + second.px, first.py + second.py))
        separation = abs(np.arctan2(np.sin(first.phi-second.phi),
                                    np.cos(first.phi-second.phi)))
        acoplanarity = float(np.pi-separation)
    return pt, qt, acoplanarity, len(accepted), sum(j.pt > PT_EDGES[-1] for j in accepted)

def tree_diagnostics(trees):
    branches = sum(bool(p['daughters']) for t in trees for p in t['particles'])
    roots = np.sum([t['particles'][0]['four_vector'] for t in trees], axis=0)
    leaves = np.sum([p['four_vector'] for t in trees for p in t['particles']
                     if not p['daughters']], axis=0)
    residual = leaves-roots
    return (branches, float(np.hypot(residual[1], residual[2])),
            float(np.linalg.norm(residual[1:])), residual)

_PDF = None
DEFAULT_OUTPUT = ROOT/'results/targeted_marginal_2097152'
SEED_STREAMS = ('64-bit SeedSequence([seed,block,event,stream]): 0 hard, '
                '1 beam choice, 2 beam1 ISR, 3 beam2 ISR, root index plus10 FSR')
DEFAULT_FRACTIONS = (0.203125, 0.2265625, 0.3359375, 0.171875, 0.0625)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def precision_seed_for(seed, block, event, stream):
    """Independent 64-bit stream from the frozen SeedSequence key layout."""
    return int(np.random.SeedSequence([seed, block, event, stream]).generate_state(
        1, dtype=np.uint64)[0])


def config_hash(config):
    raw = dict(config)
    raw.pop('config_hash', None)
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def fractions_hash(fractions):
    return hashlib.sha256(json.dumps(list(fractions), allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def expected_stratum_counts(fractions, n, populated_mask):
    """Mirror the frozen hard sampler's positive-support rounding rule."""
    fractions = np.asarray(fractions, dtype=float)
    populated = np.asarray(populated_mask, dtype=bool)
    if fractions.shape != populated.shape or not np.any(populated):
        raise ValueError('Invalid populated stratum mask')
    available = np.flatnonzero(populated)
    weights = fractions[available]/fractions[available].sum()
    raw = n*weights
    counts = np.maximum(np.floor(raw).astype(int), 1)
    while counts.sum() > n:
        eligible = np.flatnonzero(counts > 1)
        if not len(eligible):
            raise ValueError('Cannot allocate positive stratum support')
        counts[eligible[np.argmin(raw[eligible]-counts[eligible])]] -= 1
    while counts.sum() < n:
        counts[int(np.argmax(raw-counts))] += 1
    full = np.zeros(len(fractions), dtype=int)
    full[available] = counts
    return full


BASE_SETTINGS = {'events_per_block': 128, 'candidates': 2560, 'isr_nz': 96, 'threshold_gap_fraction': 1e-09, 'threshold_tolerance': 1e-07, 'sqrt_s': 200.0, 'hard_ptmin': 3.0, 'eta_max': 1.0, 'jet_R': 0.6, 'ktmin': 0.0, 'zmin': 0.03, 'diagnostic_columns': ['qT', 'acoplanarity', 'rT_map', 'full_spatial_residual', 'isr_branches', 'fsr_branches', 'veto_count', 'proposal_count', 'unpolarized_weight', 'polarized_weight', 'spin_score', 'accepted_jets', 'pt_overflow_count'], 'threshold_diagnostic_columns': ['tail_proposal_count', 'maximum_gain_l1_relative_bound', 'minimum_log_gap']}

def make_config(args):
    config = BASE_SETTINGS.copy()
    fractions = [float(x) for x in args.strata_fractions]
    if len(fractions)!=5 or not all(np.isfinite(x) and x>0 for x in fractions) or not np.isclose(sum(fractions),1.,rtol=0.,atol=1e-12):
        raise ValueError('Require five positive fractions summing to one')
    config.update(schema=2, blocks=args.blocks, seed=args.seed,
        variants=list(VARIANTS), pt_edges=PT_EDGES.tolist(), qt_edges=QT_EDGES.tolist(), strata_edges=STRATA.tolist(),
        strata_fractions=fractions, strata_fractions_sha256=fractions_hash(fractions),
        pdf_cache_sha256=digest(args.pdf_cache),
        source_sha256={p.name:digest(p) for p in sorted(ROOT.glob('*.py'))},
        seed_streams=SEED_STREAMS, estimator_sha256=digest(ROOT/'event_weights.py'),
        cache_adapter_sha256=digest(ROOT/'event_weights.py'),
        old_precision_config_hash=None, parent_driver_sha256=None,
        physics_comparison={'standalone':True}, control_coefficient=1.)
    config['config_hash']=config_hash(config)
    return config

def check_config(config, args):
    if config_hash(config) != config.get('config_hash'):
        raise ValueError('Prepared configuration self-hash mismatch')
    if config != make_config(args):
        raise ValueError('Prepared configuration differs from current code or arguments')


def initialize(cache):
    global _PDF
    _PDF = load_pdf(cache)


def dense_born(hard, candidates):
    integrand = hard.last_candidate_born_jet_integrand_by_beam
    pt = hard.last_candidate_kinematics['pt']
    pp, pm = integrand['pp'], integrand['pm']
    dense_u = np.histogram(pt, PT_EDGES, weights=.5*(pp+pm))[0]/candidates
    dense_d = np.histogram(pt, PT_EDGES, weights=.5*(pp-pm))[0]/candidates
    return dense_u, dense_d


def run_block(task):
    block, config, directory = task
    target = Path(directory)/f'block_{block:05d}.npz'
    if target.exists():
        raise FileExistsError(target)
    begin = time.perf_counter()
    n = config['events_per_block']
    hard_seed = precision_seed_for(config['seed'], block, 0, 0)
    hard = AllChannelHardSampler(_PDF, sqrts=200., ptmin=3., ymax=1., seed=hard_seed)
    events, importance, norm = hard.sample_mixture(
        n, candidates=config['candidates'], strata_edges=STRATA,
        strata_fractions=config['strata_fractions'])
    dense_lo_u, dense_lo_d = dense_born(hard, config['candidates'])
    candidate_pt = hard.last_candidate_kinematics['pt']
    candidate_weights = hard.last_candidate_integrand_by_beam
    candidate_mixture = .5*(candidate_weights['pp']+candidate_weights['pm'])
    hard_stratum_integrals = np.asarray([
        np.mean(np.where((candidate_pt >= low)&(candidate_pt < high),
                         candidate_mixture, 0.))
        for low, high in zip(STRATA[:-1], STRATA[1:])])
    selected_strata = np.asarray(hard.last_selected_strata, dtype=np.int8)
    stratum_counts = np.asarray(hard.last_strata_counts, dtype=np.int32)
    hard_event_pt = np.asarray([event.q for event in events])
    if (selected_strata.shape != (n,) or stratum_counts.shape != (len(STRATA)-1,)
            or hard_event_pt.shape != (n,) or stratum_counts.sum() != n):
        raise ValueError('Hard-stratum bookkeeping mismatch')
    if not np.array_equal(np.bincount(selected_strata, minlength=len(STRATA)-1), stratum_counts):
        raise ValueError('Hard-stratum counts do not match selected labels')
    expected_counts = expected_stratum_counts(
        config['strata_fractions'], n, hard_stratum_integrals > 0)
    if not np.array_equal(stratum_counts, expected_counts):
        raise ValueError('Hard-stratum allocation differs from requested fractions')
    if np.any((hard_event_pt < STRATA[selected_strata])
              | (hard_event_pt >= STRATA[selected_strata+1])):
        raise ValueError('Hard event lies outside selected stratum')
    shape = (len(VARIANTS), n)
    nb = len(PT_EDGES)-1
    nq = len(QT_EDGES)-1
    event_pt_u = np.zeros(shape+(nb,))
    event_pt_d = np.zeros_like(event_pt_u)
    old_event_pt_d = np.zeros_like(event_pt_u)
    event_qt_u = np.zeros(shape+(nq,))
    event_qt_d = np.zeros_like(event_qt_u)
    dijet_u = np.zeros(len(VARIANTS))
    dijet_d = np.zeros(len(VARIANTS))
    diagnostics = np.full(shape+(13,), np.nan)
    threshold_diagnostics = np.zeros(shape+(3,))
    born_counts = np.zeros((n, nb))
    hard_event_wu = np.zeros(n)
    hard_event_wd = np.zeros(n)
    posterior_event_wd = np.zeros(shape)
    old_posterior_event_wd = np.zeros(shape)
    spin_score = np.zeros(shape)
    old_spin_score = np.zeros(shape)
    seeds = np.zeros((n, 5), dtype=np.uint64)
    beam_choices = np.zeros(n, dtype=np.int8)
    scale = norm['mixture_cross_section_arb']/n
    for ie, event in enumerate(events):
        wp, wm = float(importance['pp'][ie]), float(importance['pm'][ie])
        wu = .5*(wp+wm)
        if not np.isfinite(wu) or wu <= 0:
            raise ValueError('Invalid unpolarized weight')
        hard_event_wu[ie], hard_event_wd[ie] = wu, .5*(wp-wm)
        seeds[ie] = [precision_seed_for(config['seed'], block, ie, k) for k in range(1, 6)]
        h2 = 1 if np.random.default_rng(int(seeds[ie, 0])).random() < wp/(wp+wm) else -1
        beam_choices[ie] = h2
        born_counts[ie] = jet_observables(cluster_born_event(event))[0]
        for iv, variant in enumerate(VARIANTS):
            histories, controllers = [], []
            for ib, (pid, helicity, x, H) in enumerate(
                    ((event.pid1, event.h1, event.x1, 1),
                     (event.pid2, event.h2, event.x2, h2))):
                isr = CachedOrderingISR(_PDF, ordering=variant,
                    seed=int(seeds[ie, ib+1]), beam_energy=100., nz=config['isr_nz'], eps=1e-5,
                    threshold_gap_fraction=config['threshold_gap_fraction'],
                    threshold_tolerance=config['threshold_tolerance'])
                histories.append(isr.shower_leg(pid, helicity, x, event.q, beam=ib+1, H=H))
                controllers.append(isr)
            old_score = posterior_spin_score(
                wp, wm, h2, histories[1]['log_opposite_proton_likelihood'])
            score = cached_marginalized_spin_score(event, histories, _PDF, controllers)
            old_spin_score[iv, ie] = old_score
            spin_score[iv, ie] = score
            old_posterior_event_wd[iv, ie] = wu*old_score
            posterior_event_wd[iv, ie] = wu*score
            roots = [(event.pid3, event.h3, event.p3, event.q, 'hard_outgoing'),
                     (event.pid4, event.h4, event.p4, event.q, 'hard_outgoing')]
            for history in histories:
                for vertex in history['vertices']:
                    vector = tuple(vertex['sister_p'])
                    roots.append((vertex['sister_pid'], vertex['sister_h'], vector,
                                  min(vertex['q'], vector[0]), 'ISR_sister'))
            trees = []
            for ir, (pid, helicity, vector, qstart, origin) in enumerate(roots):
                root_seed = precision_seed_for(config['seed'], block, ie, ir+10)
                fsr = OrderedFinalStateShower(_PDF, ordering=variant, ktmin=0., zmin=.03,
                                              seed=root_seed)
                tree = fsr.shower(pid, helicity, vector[0], qstart,
                                  root_label=f'{origin}_{ir}', root_four_vector=vector)
                tree['origin'] = origin
                trees.append(tree)
            jets = cluster_shower_event(dict(isr=histories, fsr=trees), R=.6)
            counts, qt, acoplanarity, accepted, pt_tail = jet_observables(jets)
            event_pt_u[iv, ie] = wu*counts
            event_pt_d[iv, ie] = wu*score*counts
            old_event_pt_d[iv, ie] = wu*old_score*counts
            if np.isfinite(qt):
                qcounts = np.histogram([qt], QT_EDGES)[0]
                event_qt_u[iv, ie] = wu*qcounts
                event_qt_d[iv, ie] = wu*score*qcounts
                dijet_u[iv] += wu
                dijet_d[iv] += wu*score
            fsr_branches, residual, spatial, _ = tree_diagnostics(trees)
            tail = [p for history in histories for p in history.get('proposals', [])
                    if p.get('threshold_tail', False)]
            if tail:
                threshold_diagnostics[iv, ie] = (
                    len(tail), max(float(bound) for proposal in tail
                                   for bound in proposal['gain_l1_relative_bound']),
                    min(float(proposal['log_gap']) for proposal in tail))
            diagnostics[iv, ie] = (
                qt, acoplanarity, residual, spatial,
                sum(len(h['vertices']) for h in histories), fsr_branches,
                sum(h.get('veto_count', 0) for h in histories),
                sum(len(h.get('proposals', [])) for h in histories),
                wu, wu*old_score, old_score, accepted, pt_tail)
    born_u = hard_event_wu@born_counts
    born_d = hard_event_wd@born_counts
    np.testing.assert_allclose(
        scale*hard_event_wu,
        hard_stratum_integrals[selected_strata]/stratum_counts[selected_strata],
        rtol=5e-13, atol=0.)
    ps_u = dense_lo_u[None, :] + scale*(event_pt_u.sum(axis=1)
                                       - hard_event_wu[None, :]@born_counts)
    ps_d = dense_lo_d[None, :] + scale*(event_pt_d.sum(axis=1)
                                       - posterior_event_wd@born_counts)
    old_ps_d = dense_lo_d[None, :] + scale*(old_event_pt_d.sum(axis=1)
                                           - old_posterior_event_wd@born_counts)
    raw_ps_u, raw_ps_d = scale*event_pt_u.sum(axis=1), scale*event_pt_d.sum(axis=1)
    if not all(np.all(np.isfinite(x)) for x in (ps_u, ps_d, raw_ps_u, raw_ps_d)):
        raise ValueError('Nonfinite precision estimate')
    metadata = dict(schema=2, block=block, config_hash=config['config_hash'],
                    events=n, candidates=config['candidates'], hard_seed=hard_seed,
                    requested_strata_fractions=config['strata_fractions'],
                    strata_fractions_sha256=config['strata_fractions_sha256'],
                    old_precision_config_hash=config['old_precision_config_hash'],
                    physics_comparison=config['physics_comparison'],
                    parent_driver_sha256=config['parent_driver_sha256'],
                    control_coefficient=1., no_replay=True, checks_passed=True,
                    seed_layout=config['seed_streams'], seed_bits=64,
                    estimator_sha256=config['estimator_sha256'],
                    cache_adapter_sha256=config['cache_adapter_sha256'],
                    wall_seconds=time.perf_counter()-begin)
    payload = dict(ps_u=ps_u, ps_d=ps_d, raw_ps_u=raw_ps_u, raw_ps_d=raw_ps_d,
        old_ps_d=old_ps_d, old_raw_ps_d=scale*old_event_pt_d.sum(axis=1),
        dense_lo_u=dense_lo_u, dense_lo_d=dense_lo_d,
        pt_u=event_pt_u.sum(axis=1), pt_d=event_pt_d.sum(axis=1),
        qt_u=event_qt_u.sum(axis=1), qt_d=event_qt_d.sum(axis=1),
        dijet_u=dijet_u, dijet_d=dijet_d,
        born_u=born_u, born_d=born_d, born_event_counts=born_counts,
        hard_event_wu=hard_event_wu, hard_event_wd=hard_event_wd,
        posterior_event_wd=posterior_event_wd,
        old_posterior_event_wd=old_posterior_event_wd,
        spin_score=spin_score, old_spin_score=old_spin_score,
        event_pt_u=event_pt_u, event_pt_d=event_pt_d,
        old_event_pt_d=old_event_pt_d, event_qt_u=event_qt_u, event_qt_d=event_qt_d,
        diagnostics=diagnostics, threshold_diagnostics=threshold_diagnostics,
        normalization=np.asarray(scale), seeds=seeds, beam_choices=beam_choices,
        selected_strata=selected_strata, stratum_counts=stratum_counts,
        hard_event_pt=hard_event_pt,
        hard_stratum_integrals=hard_stratum_integrals,
        hard_seed=np.asarray(hard_seed, dtype=np.uint64),
        hard_normalization=np.asarray(json.dumps(norm)),
        config_hash=np.asarray(config['config_hash']), metadata=np.asarray(json.dumps(metadata)))
    with target.open('xb') as stream:
        np.savez_compressed(stream, **payload)
    return block, metadata['wall_seconds']


def verify_blocks(directory, config, ids):
    for block in ids:
        path = directory/f'block_{block:05d}.npz'
        with np.load(path, allow_pickle=False) as data:
            if str(data['config_hash']) != config['config_hash']:
                raise ValueError(f'Block {block} configuration mismatch')
            if int(data['hard_seed']) != precision_seed_for(config['seed'], block, 0, 0):
                raise ValueError(f'Block {block} hard seed mismatch')
            if data['event_pt_u'].shape != (3, 128, len(PT_EDGES)-1):
                raise ValueError(f'Block {block} shape mismatch')
            selected = data['selected_strata']
            counts = data['stratum_counts']
            pt = data['hard_event_pt']
            integrals = data['hard_stratum_integrals']
            if (selected.shape != (128,) or counts.shape != (len(STRATA)-1,)
                    or pt.shape != (128,) or integrals.shape != (len(STRATA)-1,)):
                raise ValueError(f'Block {block} stratum bookkeeping shape mismatch')
            if np.any(selected < 0) or np.any(selected >= len(STRATA)-1):
                raise ValueError(f'Block {block} selected stratum is out of range')
            if (not np.array_equal(np.bincount(selected, minlength=len(STRATA)-1), counts)
                    or np.any((pt < STRATA[selected]) | (pt >= STRATA[selected+1]))
                    or not np.array_equal(counts, expected_stratum_counts(
                        config['strata_fractions'], 128, integrals > 0))):
                raise ValueError(f'Block {block} stratum bookkeeping mismatch')
            np.testing.assert_allclose(
                data['normalization']*data['hard_event_wu'],
                integrals[selected]/counts[selected], rtol=5e-13, atol=0.)
            metadata = json.loads(str(data['metadata']))
            if (metadata['strata_fractions_sha256'] != config['strata_fractions_sha256']
                    or metadata['requested_strata_fractions'] != config['strata_fractions']
                    or metadata['old_precision_config_hash'] != config['old_precision_config_hash']):
                raise ValueError(f'Block {block} requested fractions mismatch')


def write_json_exclusive(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--pdf-cache', type=Path,
                        default=SOURCE/'data/input/pdf_cache_nnpdf361.npz')
    parser.add_argument('--blocks', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=781006600)
    parser.add_argument('--strata-fractions', type=float, nargs=5,
                        default=DEFAULT_FRACTIONS,
                        metavar=('F0', 'F1', 'F2', 'F3', 'F4'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--block-start', type=int, default=0)
    parser.add_argument('--block-count', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--verify-complete', action='store_true')
    args = parser.parse_args()
    if args.blocks < 2 or args.workers < 1 or args.seed < 0:
        parser.error('Require at least two blocks, positive workers, and nonnegative seed')
    count = args.block_count if args.block_count is not None else args.blocks-args.block_start
    if args.block_start < 0 or count < 1 or args.block_start+count > args.blocks:
        parser.error('Invalid block coverage')
    config = make_config(args)
    config_path = args.output/'configuration.json'
    if args.prepare_only:
        args.output.mkdir(parents=True, exist_ok=True)
        if config_path.exists():
            check_config(json.loads(config_path.read_text()), args)
        else:
            write_json_exclusive(config_path, config)
        print(f'Prepared {config_path} with hash {config["config_hash"]}', flush=True)
        return
    if not config_path.exists():
        raise FileNotFoundError('Run --prepare-only before worker groups')
    check_config(json.loads(config_path.read_text()), args)
    if args.verify_complete:
        ids = list(range(args.blocks))
        verify_blocks(args.output, config, ids)
        complete = args.output/'complete.json'
        record = dict(blocks=args.blocks, block_ids=ids, config_hash=config['config_hash'])
        if complete.exists():
            if json.loads(complete.read_text()) != record:
                raise ValueError('Existing completion record mismatch')
        else:
            write_json_exclusive(complete, record)
        print(f'Verified all {args.blocks} blocks', flush=True)
        return
    ids = list(range(args.block_start, args.block_start+count))
    group = args.output/f'group_{args.block_start:05d}_{count:05d}.json'
    if group.exists():
        raise FileExistsError(group)
    for block in ids:
        if (args.output/f'block_{block:05d}.npz').exists():
            raise FileExistsError(f'Block {block} already exists')
    tasks = [(block, config, str(args.output)) for block in ids]
    if args.workers == 1:
        initialize(args.pdf_cache)
        results = map(run_block, tasks)
        for block, seconds in results:
            print(f'Block {block} complete in {seconds:.1f} s', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(args.pdf_cache,)) as pool:
            for block, seconds in pool.map(run_block, tasks):
                print(f'Block {block} complete in {seconds:.1f} s', flush=True)
    verify_blocks(args.output, config, ids)
    write_json_exclusive(group, dict(block_start=args.block_start, block_count=count,
                                     block_ids=ids, config_hash=config['config_hash']))
    print(f'Verified group {args.block_start}:{args.block_start+count}', flush=True)


if __name__ == '__main__':
    main()
