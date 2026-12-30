"""Generate independent weighted and explicit-helicity variable-flavour multiplicities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'multiplicity/weighted'))
sys.path.insert(0, str(ROOT / 'codes'))
from multiplicity import WeightedMultiplicityShower
from fixed_helicity_shower import FixedHelicityShower

def source_hashes():
    names = ['multiplicity/run_variable_multiplicity.py', 'multiplicity/weighted/multiplicity.py', 'multiplicity/weighted/params.py', 'multiplicity/weighted/Gluonic_alphaS_MC.py', 'codes/fixed_helicity_shower.py']
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names}

def run_batch(task):
    cfg, output, method, initial, index, n, identity = task
    path = Path(output) / 'batches' / f'{method}_{initial}_{index:05d}.npz'
    seed = int(np.random.SeedSequence([cfg['seed'], int(method == 'weighted'), initial, index]).generate_state(1)[0])
    metadata = json.dumps(dict(configuration=identity, method=method, initial=initial, index=index, n=n, seed=seed), sort_keys=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if str(d['metadata']) != metadata:
                raise ValueError(f'Existing batch has different settings: {path}')
            for key in ('all_N', 'resolved_N', 'log_W', 'log_branching_W', 'log_survival_W', 'heavy_N'):
                if d[key].shape != (n,) or not np.all(np.isfinite(d[key])):
                    raise ValueError(f'Invalid existing batch: {path}')
        return f'Already complete: {path.name}'
    if method == 'weighted':
        shower = WeightedMultiplicityShower(q=cfg['q'], q0=cfg['q0'], zmin=cfg['zmin'], seed=seed, pair_floor=cfg['pair_floor'], physical_mixture=cfg['physical_mixture'])
    else:
        shower = FixedHelicityShower(q=cfg['q'], q0=cfg['q0'], zmin=cfg['zmin'], seed=seed, variable_nf=True)
    arrays = {k: np.zeros(n, dtype=int if k.endswith('_N') else float) for k in ('all_N', 'resolved_N', 'heavy_N', 'log_W', 'log_branching_W', 'log_survival_W')}
    for i in range(n):
        if method == 'weighted':
            event = shower.run_event(initial)
            energy, flavour = (event.energies, event.flavours)
            arrays['log_W'][i] = event.log_weight
            arrays['log_branching_W'][i] = event.log_branching_weight
            arrays['log_survival_W'][i] = event.log_survival_weight
        else:
            leaves = shower.run_event(initial, 1)
            energy = np.array([p.energy for p in leaves])
            flavour = np.array([p.flavor for p in leaves])
        if not np.isclose(energy.sum(), 1, rtol=0, atol=1e-10):
            raise RuntimeError('Energy not conserved')
        arrays['all_N'][i] = len(energy)
        arrays['resolved_N'][i] = np.count_nonzero(energy > cfg['xcut'])
        arrays['heavy_N'][i] = np.count_nonzero(abs(flavour) > 3)
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, metadata=metadata, **arrays)
    temporary.replace(path)
    return f'Complete: {path.name} ({n} events)'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=int, default=1000, help='Events per method and initial species (four configurations)')
    p.add_argument('--batch-size', type=int, default=100)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seed', type=int, default=2026120801)
    p.add_argument('--q', type=float, default=91.2)
    p.add_argument('--q0', type=float, default=1.0)
    p.add_argument('--zmin', type=float, default=5e-05)
    p.add_argument('--xcut', type=float, default=5e-05)
    p.add_argument('--pair-floor', type=float, default=0.0, help='Optional nonnegative constant in the pair proposal; zero retains the original proposal')
    p.add_argument('--physical-mixture', type=float, default=0.9, help='Physical-kernel mixture coefficient, 0 to 1; multiplicity clock is V_a')
    args = p.parse_args()
    if args.events < 2 or args.batch_size < 1 or args.workers < 1 or (args.seed < 0):
        p.error('Invalid counts or seed')
    if not args.zmin <= args.xcut < 1:
        p.error('Require zmin <= xcut < 1 for the stopped-leaf multiplicity definition')
    weighted = WeightedMultiplicityShower(args.q, args.q0, args.zmin, pair_floor=args.pair_floor, physical_mixture=args.physical_mixture)
    fixed = FixedHelicityShower(q=args.q, q0=args.q0, zmin=args.zmin, variable_nf=True)
    if not np.allclose(weighted.ends, fixed.segment_ends, rtol=1e-13, atol=0):
        raise ValueError('Weighted and helicity-resolved evolution intervals differ')
    cfg = {k: v for k, v in vars(args).items() if k not in ('output', 'workers')}
    cfg.update(clock='physical', event_likelihood='vertex A/V * P/G; event survival weight is unity', source_sha256=source_hashes(), segments=fixed.describe_evolution(), terminal_rule='Freeze heavy flavours below threshold; stop all leaves at energy fraction <= zmin', weighted_proposal='Mixed positive proposal with physical V clock; branching-only multiplicity likelihood')
    identity = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'batches').mkdir(exist_ok=True)
    config_path = args.output / 'configuration.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != cfg:
            raise ValueError('Configuration changed; use a new output directory')
    else:
        config_path.write_text(json.dumps(cfg, indent=2) + '\n')
    tasks = [(cfg, str(args.output), method, initial, i, min(args.batch_size, args.events - start), identity) for method in ('fixed', 'weighted') for initial in (1, 0) for i, start in enumerate(range(0, args.events, args.batch_size))]
    if args.pair_floor == 0 and args.physical_mixture == 0:
        print('Zero-floor pair proposal: weighted uncertainty estimates may be unstable; inspect weight diagnostics.', flush=True)
    print(f'{len(tasks)} batches; {4 * args.events} total trees', flush=True)
    if args.workers == 1:
        for task in tasks:
            print(run_batch(task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run_batch, tasks):
                print(result, flush=True)
    print('Generation complete. Run analyze_variable_multiplicity.py on this directory.')
if __name__ == '__main__':
    main()
