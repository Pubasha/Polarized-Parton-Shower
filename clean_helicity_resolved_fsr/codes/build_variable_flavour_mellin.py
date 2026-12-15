#!/usr/bin/env python3
"""Build the piecewise Mellin benchmark for Q -> Q0 threshold evolution."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from variable_flavour_mellin import (  # noqa: E402
    ANALYTIC_DIR,
    VariableFlavourJetFunction,
)


DEFAULT_OUTPUT = ROOT / "data" / "variable_nf_explicit" / "analytic"


def invert_current_state(jetff, z, initial):
    return np.asarray([jetff.mellin.invert(x, jetff.LO[initial]) for x in z])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=float, default=91.2)
    parser.add_argument("--q0", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mellin-points", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not 0.0 < args.q0 < args.q:
        parser.error("require 0 < --q0 < --q")

    output = args.output / (
        f"mellin_vfns:Q{args.q:.6f}:Q0{args.q0:.6f}.npz"
    )
    if output.exists() and not args.force:
        print(f"Using existing {output}")
        return

    sys.path.insert(0, str(ANALYTIC_DIR))
    try:
        from mellin import MELLIN

        z = np.unique(
            np.concatenate(
                (
                    np.geomspace(5.0e-5, 0.1, 420),
                    np.linspace(0.1, 1.0 - 5.0e-5, 580),
                )
            )
        )
        mellin = MELLIN(
            npts=args.mellin_points,
            c=2.0,
            phi=3.0 * np.pi / 4.0,
            shift=0,
        )
        jetff = VariableFlavourJetFunction(mellin, nf=5)
        result = {"z": z}

        for final_state, component in (("quarks", "sigma"), ("gluon", "gluon")):
            jetff.evolve(args.q0**2, args.q**2, final_state=final_state)
            for initial in ("u", "g"):
                result[f"{initial}_{component}"] = invert_current_state(
                    jetff, z, initial
                )
    finally:
        sys.path.pop(0)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        Q=np.array(args.q),
        Q0=np.array(args.q0),
        mc=np.array(1.51),
        mb=np.array(4.92),
        **result,
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
