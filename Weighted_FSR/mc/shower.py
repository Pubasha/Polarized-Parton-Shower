from pathlib import Path

from numba import njit
import numpy as np

import params as par
from Gluonic_alphaS_MC import evolution_segments


def proposal_rates():
    lo = par.Zmin
    hi = 1.0 - par.Zmin
    q_rate = 0.5 * par.CF * (
        -(hi - lo) * (2.0 + hi + lo)
        - 4.0 * np.log((1.0 - hi) / (1.0 - lo))
    )
    gg_rate = par.CA * (
        np.log(hi / (1.0 - hi)) - np.log(lo / (1.0 - lo))
    )
    pair_rate_per_flavour = (0.5 - lo) ** 2
    return q_rate, gg_rate, pair_rate_per_flavour


@njit(cache=True)
def _bin_index(edges, value):
    lo = 0
    hi = edges.size
    while lo < hi:
        mid = (lo + hi) // 2
        if value < edges[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo - 1


@njit(cache=True)
def _run_histogram_batch(
    nevents,
    parent,
    seed,
    edges,
    segment_ends,
    segment_nfs,
    invert_q,
    invert_gg,
    invert_gqq,
    q_rate,
    gg_rate,
    pair_rate_per_flavour,
):
    np.random.seed(seed)
    nbins = edges.size - 1
    sigma = np.zeros(nbins)
    gluon = np.zeros(nbins)

    capacity = 2048
    stack_flavour = np.empty(capacity, dtype=np.int64)
    stack_energy = np.empty(capacity)
    stack_weight = np.empty(capacity)
    stack_time = np.empty(capacity)
    stack_segment = np.empty(capacity, dtype=np.int64)

    for _ in range(nevents):
        size = 1
        stack_flavour[0] = parent
        stack_energy[0] = 1.0
        stack_weight[0] = 1.0
        stack_time[0] = 0.0
        stack_segment[0] = 0

        while size:
            size -= 1
            flavour = stack_flavour[size]
            energy = stack_energy[size]
            weight = stack_weight[size]
            time = stack_time[size]
            isegment = stack_segment[size]

            terminal = False
            frozen_at_threshold = False
            while not terminal:
                nf = segment_nfs[isegment]
                if flavour != 0 and abs(flavour) > nf:
                    # The heavy quark is no longer an active massless shower
                    # degree of freedom.  It does not split further, but it is
                    # still an observable final quark and must be histogrammed.
                    frozen_at_threshold = True
                    break

                pair_rate = nf * pair_rate_per_flavour
                g_proposal_rate = gg_rate + pair_rate
                beta0 = (
                    11.0 / 3.0 * par.CA - 2.0 / 3.0 * nf
                )
                # Sample the polarized loss directly: S_g, not A_g.
                target_rate = gg_rate - 0.5 * beta0 if flavour == 0 else q_rate
                if target_rate <= 0.0 or not np.isfinite(target_rate):
                    raise ValueError('Polarized target clock must be positive and finite')
                remaining = segment_ends[isegment] - time
                dt = -np.log(np.random.random()) / target_rate

                if dt >= remaining:
                    if isegment + 1 == segment_ends.size:
                        terminal = True
                    else:
                        isegment += 1
                        time = segment_ends[isegment - 1]
                    continue

                split_time = time + dt
                if flavour == 0:
                    # Channel/z sampling still uses G/A. Both daughters
                    # receive A_g/S_g; there is no interval weight.
                    weight *= g_proposal_rate / target_rate
                    if np.random.random() < gg_rate / g_proposal_rate:
                        z = invert_gg[np.random.randint(invert_gg.size)]
                        p1 = 2.0 * par.CA * (
                            1.0 / (1.0 - z) - 2.0 * z + 1.0
                        )
                        p2 = 2.0 * par.CA * (
                            1.0 / z - 2.0 * (1.0 - z) + 1.0
                        )
                        proposal = 0.5 * (p1 + p2)
                        w1 = 0.5 * p1 / proposal
                        w2 = 0.5 * p2 / proposal
                        f1 = 0
                        f2 = 0
                    else:
                        z = invert_gqq[np.random.randint(invert_gqq.size)]
                        chosen_flavour = np.random.randint(1, nf + 1)
                        sign = 1.0 if z >= 0.5 else -1.0
                        w1 = sign
                        w2 = -sign
                        f1 = chosen_flavour
                        f2 = -chosen_flavour
                else:
                    z = invert_q[np.random.randint(invert_q.size)]
                    proposal = par.CF * (1.0 + z * z) / (1.0 - z)
                    w1 = 1.0
                    w2 = par.CF * (1.0 + z) / proposal
                    f1 = flavour
                    f2 = 0

                e1 = z * energy
                e2 = (1.0 - z) * energy
                if e1 >= edges[0]:
                    stack_flavour[size] = f1
                    stack_energy[size] = e1
                    stack_weight[size] = weight * w1
                    stack_time[size] = split_time
                    stack_segment[size] = isegment
                    size += 1
                if e2 >= edges[0]:
                    stack_flavour[size] = f2
                    stack_energy[size] = e2
                    stack_weight[size] = weight * w2
                    stack_time[size] = split_time
                    stack_segment[size] = isegment
                    size += 1
                break

            if terminal or frozen_at_threshold:
                ibin = _bin_index(edges, energy)
                if 0 <= ibin < nbins:
                    if flavour == 0:
                        gluon[ibin] += weight
                    else:
                        sigma[ibin] += weight

    return sigma, gluon


class DGLAP:

    def __init__(self, q=91.2, qr=1.0, table_dir=None):
        self.q = float(q)
        self.qr = float(qr)
        self.segments = evolution_segments(self.q, self.qr)
        if table_dir is None:
            table_dir = Path(__file__).resolve().parent / "tables"
        table_dir = Path(table_dir)
        self.invert_q = np.load(table_dir / "polarized_split:InvertPq.npy")
        self.invert_gg = np.load(table_dir / "polarized_split:InvertPg_gg.npy")
        self.invert_gqq = np.load(table_dir / "polarized_split:InvertPg_qqbar.npy")
        self.q_rate, self.gg_rate, self.pair_rate_per_flavour = proposal_rates()

        times = np.asarray([segment.shower_time for segment in self.segments])
        self.segment_ends = np.cumsum(times)
        self.segment_nfs = np.asarray(
            [segment.nf for segment in self.segments], dtype=np.int64
        )

    def describe_evolution(self):
        return [
            {
                "high": segment.high,
                "low": segment.low,
                "nf": segment.nf,
                "alpha_high": segment.alpha_high,
                "alpha_low": segment.alpha_low,
                "shower_time": segment.shower_time,
            }
            for segment in self.segments
        ]

    def run_histograms(self, nevents, parent, edges, seed):
        """Return normalized all-quark J_Sigma and J_g histogram densities."""
        sigma, gluon = _run_histogram_batch(
            int(nevents),
            int(parent),
            int(seed),
            np.asarray(edges, dtype=float),
            self.segment_ends,
            self.segment_nfs,
            self.invert_q,
            self.invert_gg,
            self.invert_gqq,
            self.q_rate,
            self.gg_rate,
            self.pair_rate_per_flavour,
        )
        widths = np.diff(edges)
        return sigma / nevents / widths, gluon / nevents / widths
