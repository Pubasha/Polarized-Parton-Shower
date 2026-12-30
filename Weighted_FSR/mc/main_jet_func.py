from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from shower import DGLAP


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/one_gev"


def histogram_edges():
    low = np.geomspace(1.0e-3, 0.1, 22)
    high = np.linspace(0.1, 0.99, 38)
    return np.concatenate((low, high[1:]))


class build_mc:
    def run_mc1(self, setup):
        q = float(setup["Q"])
        qr = float(setup["QR"])
        parent = int(setup["ParentParton"])
        nevents = int(setup["nevents"])
        seed = int(setup["seed"])
        path = Path(setup["path"])
        edges = np.asarray(setup.get("edges", histogram_edges()))

        shower = DGLAP(q=q, qr=qr, table_dir=setup.get("table_dir"))
        sigma, gluon = shower.run_histograms(nevents, parent, edges, seed)
        path.mkdir(parents=True, exist_ok=True)
        output = path / (
            f"mc:modevariableflavourfrozenheavy:Q{q:.6f}:QR{qr:.6f}:"
            f"pp{parent}:seed{seed}:evt{nevents}.npz"
        )
        np.savez_compressed(
            output,
            edges=edges,
            JSigma=sigma,
            Jg=gluon,
            Q=q,
            QR=qr,
            R=qr / q,
            parent=parent,
            nevents=nevents,
            seed=seed,
            clock=np.asarray("polarized_target_S"),
            segment_description=np.asarray(
                shower.describe_evolution(), dtype=object
            ),
        )
        print("Saved:", output)
        return output


class build_jetfunc:

    def get_spectrum(self, setup):
        path_mc = Path(setup["path_mc"])
        path_jet = Path(setup["path_jet"])
        q = float(setup["Q"])
        qr = float(setup["QR"])
        parent = int(setup["pp"])
        token = f"modevariableflavourfrozenheavy:Q{q:.6f}:QR{qr:.6f}:pp{parent}:"
        files = sorted(p for p in path_mc.glob("*.npz") if token in p.name)
        if not files:
            raise FileNotFoundError(f"no batches matching {token}")

        sigma_batches = []
        gluon_batches = []
        batch_events = []
        total_events = 0
        edges = None
        clocks = set()
        for filename in files:
            data = np.load(filename, allow_pickle=True)
            clocks.add(str(data["clock"]) if "clock" in data else "legacy_proposal_A")
            if len(clocks) > 1:
                raise ValueError("Do not combine target-clock and legacy proposal-clock batches")
            if edges is None:
                edges = data["edges"]
            elif not np.array_equal(edges, data["edges"]):
                raise ValueError("all batches must use identical histogram edges")
            sigma_batches.append(data["JSigma"])
            gluon_batches.append(data["Jg"])
            batch_events.append(int(data["nevents"]))
            total_events += batch_events[-1]

        sigma_batches = np.asarray(sigma_batches)
        gluon_batches = np.asarray(gluon_batches)
        fractions = np.asarray(batch_events, dtype=float) / total_events
        sigma_mean = np.average(sigma_batches, axis=0, weights=batch_events)
        gluon_mean = np.average(gluon_batches, axis=0, weights=batch_events)
        if len(files) > 1:
            correction = 1.0 - np.sum(fractions**2)
            sigma_variance = np.sum(
                fractions[:, None] * (sigma_batches - sigma_mean) ** 2, axis=0
            ) / correction
            gluon_variance = np.sum(
                fractions[:, None] * (gluon_batches - gluon_mean) ** 2, axis=0
            ) / correction
            sigma_error = np.sqrt(sigma_variance * np.sum(fractions**2))
            gluon_error = np.sqrt(gluon_variance * np.sum(fractions**2))
        else:
            sigma_error = np.zeros_like(sigma_mean)
            gluon_error = np.zeros_like(gluon_mean)
        result = {
            "edges": edges,
            "JSigma": sigma_mean,
            "Jg": gluon_mean,
            "JSigma_error": sigma_error,
            "Jg_error": gluon_error,
            "Q": q,
            "QR": qr,
            "R": qr / q,
            "parent": parent,
            "nevents": total_events,
            "clock": next(iter(clocks)),
        }
        path_jet.mkdir(parents=True, exist_ok=True)
        output = path_jet / (
            f"jet:modevariableflavourfrozenheavy:Q{q:.6f}:QR{qr:.6f}:pp{parent}.npy"
        )
        np.save(output, result)
        print("Saved:", output)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=float, default=91.2)
    parser.add_argument("--qr", type=float, default=1.0)
    parser.add_argument("--events", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2_026_090_600)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    path_mc = args.output / "mc"
    path_jet = args.output / "jet"
    edges = histogram_edges()
    generator = build_mc()
    nbatches = (args.events + args.batch_size - 1) // args.batch_size

    # Step 1: generate initial-u and initial-g shower batches.
    for parent, offset in ((1, 10_000), (0, 20_000)):
        remaining = args.events
        for ibatch in range(nbatches):
            nthis = min(args.batch_size, remaining)
            generator.run_mc1(
                {
                    "Q": args.q,
                    "QR": args.qr,
                    "ParentParton": parent,
                    "nevents": nthis,
                    "seed": args.seed + offset + ibatch,
                    "path": path_mc,
                    "edges": edges,
                }
            )
            remaining -= nthis

    # Step 2: combine the batches into jet functions.
    builder = build_jetfunc()
    for parent in (1, 0):
        builder.get_spectrum(
            {
                "path_mc": path_mc,
                "path_jet": path_jet,
                "Q": args.q,
                "QR": args.qr,
                "pp": parent,
            }
        )


if __name__ == "__main__":
    main()
