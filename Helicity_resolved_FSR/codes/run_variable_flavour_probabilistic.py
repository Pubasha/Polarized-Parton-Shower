#!/usr/bin/env python3
"""Generate threshold-matched probabilistic-helicity batches from Q to Q0.

Branching kinematics and flavors are sampled exactly as in the explicit
fixed-helicity shower, but the helicity draw is integrated out.  Every final
leaf therefore contributes its positive probabilities p_+ and p_- to the two
histograms.  Heavy quarks made above threshold remain observable leaves and
stop evolving when the downward shower crosses their mass.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixed_helicity_shower import FixedHelicityShower, Z_MIN  # noqa: E402
from run_variable_flavour_explicit import EDGE_SETS  # noqa: E402


DEFAULT_OUTPUT = ROOT / "data" / "variable_nf_probabilistic"


def _histogram(energy, flavor, probabilities, edges, component):
    if component == "sigma":
        selected = flavor != 0
    elif component == "gluon":
        selected = flavor == 0
    else:
        raise ValueError(component)
    return np.histogram(
        energy[selected], bins=edges, weights=probabilities[selected]
    )[0]


def run_batch(
    initial_flavor,
    batch_index,
    events_this_batch,
    total_requested_events,
    output_dir,
    initial_helicity,
    base_seed,
    q,
    q0,
    zmin,
):
    initial_name = "u" if initial_flavor == 1 else "g"
    seed = base_seed + 100_000 * initial_flavor + batch_index
    path = output_dir / "batches" / (
        f"probabilistic_vfns:initial{initial_name}:Q{q:.6f}:Q0{q0:.6f}:"
        f"h{initial_helicity:+d}:zmin{zmin:.2e}:total{total_requested_events}:"
        f"seed{seed}:evt{events_this_batch}.npz"
    )
    if path.exists():
        return initial_flavor, batch_index, True

    shower = FixedHelicityShower(
        q=q,
        q0=q0,
        variable_nf=True,
        zmin=zmin,
        seed=seed,
    )
    energies = []
    flavors = []
    plus_probabilities = []
    minus_probabilities = []
    maximum_energy_residual = 0.0
    maximum_probability_residual = 0.0
    for event in shower.run_marginalized(
        events_this_batch, initial_flavor, initial_helicity
    ):
        maximum_energy_residual = max(
            maximum_energy_residual,
            abs(sum(p.energy for p in event) - 1.0),
        )
        for particle in event:
            maximum_probability_residual = max(
                maximum_probability_residual,
                abs(
                    particle.probability_plus
                    + particle.probability_minus
                    - 1.0
                ),
            )
            energies.append(particle.energy)
            flavors.append(particle.flavor)
            plus_probabilities.append(particle.probability_plus)
            minus_probabilities.append(particle.probability_minus)

    energy = np.asarray(energies, dtype=float)
    flavor = np.asarray(flavors, dtype=np.int8)
    probability_plus = np.asarray(plus_probabilities, dtype=float)
    probability_minus = np.asarray(minus_probabilities, dtype=float)
    description = shower.describe_evolution()
    payload = {
        "nevents": np.array(events_this_batch),
        "seed": np.array(seed),
        "initial_flavor": np.array(initial_flavor),
        "initial_helicity": np.array(initial_helicity),
        "q": np.array(q),
        "q0": np.array(q0),
        "radius": np.array(q0 / q),
        "zmin": np.array(zmin),
        "segment_high": np.asarray([item["high"] for item in description]),
        "segment_low": np.asarray([item["low"] for item in description]),
        "segment_nf": np.asarray([item["nf"] for item in description]),
        "segment_time": np.asarray([item["shower_time"] for item in description]),
        "maximum_energy_residual": np.array(maximum_energy_residual),
        "maximum_probability_residual": np.array(maximum_probability_residual),
        "minimum_probability": np.array(
            min(probability_plus.min(), probability_minus.min())
        ),
        "maximum_probability": np.array(
            max(probability_plus.max(), probability_minus.max())
        ),
        "estimator": np.array("probabilistic helicity p_plus/p_minus"),
    }
    for edge_name, edges in EDGE_SETS.items():
        payload[f"edges_{edge_name}"] = edges
        for component in ("sigma", "gluon"):
            payload[f"{component}_plus_{edge_name}"] = _histogram(
                energy, flavor, probability_plus, edges, component
            )
            payload[f"{component}_minus_{edge_name}"] = _histogram(
                energy, flavor, probability_minus, edges, component
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return initial_flavor, batch_index, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=float, default=91.2)
    parser.add_argument("--q0", type=float, default=1.0)
    parser.add_argument(
        "--events", type=int, default=1_000_000,
        help="events for each of initial u and initial g",
    )
    parser.add_argument("--batch-size", type=int, default=25_000)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--initial-helicity", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--base-seed", type=int, default=3_026_091_200)
    parser.add_argument("--zmin", type=float, default=Z_MIN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.events <= 0 or args.batch_size <= 0:
        parser.error("--events and --batch-size must be positive")
    if not 0.0 < args.q0 < args.q:
        parser.error("require 0 < --q0 < --q")

    jobs = []
    for initial_flavor in (1, 0):
        remaining = args.events
        batch_index = 0
        while remaining:
            events_this_batch = min(args.batch_size, remaining)
            jobs.append(
                (
                    initial_flavor,
                    batch_index,
                    events_this_batch,
                    args.events,
                    args.output,
                    args.initial_helicity,
                    args.base_seed,
                    args.q,
                    args.q0,
                    args.zmin,
                )
            )
            remaining -= events_this_batch
            batch_index += 1

    print(
        f"Prepared {2 * args.events:,} probabilistic-helicity trees in "
        f"{len(jobs)} independent batches with {args.workers} workers."
    )
    completed = {1: 0, 0: 0}
    targets = {
        flavor: sum(job[0] == flavor for job in jobs) for flavor in completed
    }
    if args.workers == 1:
        results = (run_batch(*job) for job in jobs)
        for initial_flavor, _batch, _cached in results:
            completed[initial_flavor] += 1
            if completed[initial_flavor] == targets[initial_flavor]:
                label = "u" if initial_flavor == 1 else "g"
                print(
                    f"Complete: initial {label}, "
                    f"{targets[initial_flavor]} batches"
                )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_batch, *job) for job in jobs]
            for future in as_completed(futures):
                initial_flavor, _batch, _cached = future.result()
                completed[initial_flavor] += 1
                if completed[initial_flavor] == targets[initial_flavor]:
                    label = "u" if initial_flavor == 1 else "g"
                    print(
                        f"Complete: initial {label}, "
                        f"{targets[initial_flavor]} batches"
                    )


if __name__ == "__main__":
    main()
