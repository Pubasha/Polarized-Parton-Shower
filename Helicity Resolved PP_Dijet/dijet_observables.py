"""Dijet measurement, four-group azimuth average and positive hard proposal."""
import math,json
from pathlib import Path
import numpy as np
from hard_process import AllChannelHardSampler
def _region(eta):
    """Assign shared boundaries to the region on their positive side."""
    eta = np.asarray(eta)
    return np.where((eta >= -.8) & (eta < 0.), 0,
                    np.where((eta >= 0.) & (eta < .8), 1,
                             np.where((eta >= .8) & (eta <= 1.8), 2, -1)))


def _topology(first, second):
    a, b = np.minimum(first, second), np.maximum(first, second)
    return np.where((a == 0) & (b == 2), 0,
                    np.where((a == 1) & (b == 2), 1,
                             np.where((a == 2) & (b == 2), 2, -1)))


def select_dijet(jets):
    """Select the two leading accepted jets once, with no alternate pairing.

    Input jets follow the shared PseudoJet interface. Four-vectors in the
    returned dictionary have order (E, px, py, pz). Jets must already have
    been clustered with anti-kT R=0.6.
    """
    accepted = sorted((jet for jet in jets if -.8 <= jet.eta <= 1.8),
                      key=lambda jet: jet.pt, reverse=True)
    if len(accepted) < 2:
        return None
    first, second = accepted[:2]
    if first.pt < 8. or second.pt < 6.:
        return None
    dphi = abs(math.atan2(math.sin(first.phi-second.phi),
                          math.cos(first.phi-second.phi)))
    if dphi <= 2.*math.pi/3.:
        return None
    topology = int(_topology(_region(first.eta), _region(second.eta)))
    if topology < 0:
        return None
    vectors = np.asarray([(j.E, j.px, j.py, j.pz) for j in (first, second)], float)
    total = vectors.sum(axis=0)
    mass2 = total[0]**2-np.dot(total[1:], total[1:])
    return dict(topology=topology, mass=math.sqrt(max(0., float(mass2))),
                four_vectors=vectors)


def born_observables(pt, y3, y4):
    """Return topology and mass for back-to-back, massless Born partons.

    Inputs broadcast by NumPy rules. Unselected entries have topology -1
    and mass NaN. Both Born jets share pt, so the leading cut requires 8.
    """
    pt, y3, y4 = np.broadcast_arrays(np.asarray(pt, float), np.asarray(y3, float),
                                     np.asarray(y4, float))
    topology = _topology(_region(y3), _region(y4))
    selected = (pt >= 8.) & np.isfinite(pt) & (topology >= 0)
    topology = np.where(selected, topology, -1).astype(np.int8)
    mass = np.where(selected, 2.*pt*np.cosh(.5*(y3-y4)), np.nan)
    return topology, mass

def rotate_vectors(vectors, axis, angle):
    """Rotate spatial components with Rodrigues' formula, keeping energy."""
    vectors = np.asarray(vectors, dtype=float)
    axis = np.asarray(axis, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 4 or axis.shape != (3,):
        raise ValueError('Expected N by 4 vectors and a three-component axis')
    length = np.linalg.norm(axis)
    if not np.isfinite(vectors).all() or not np.isfinite(length) or length <= 0:
        raise ValueError('Finite vectors and a nonzero finite axis are required')
    axis = axis/length
    result = vectors.copy()
    spatial = vectors[:, 1:]
    c, s = np.cos(angle), np.sin(angle)
    result[:, 1:] = c*spatial+s*np.cross(axis, spatial)+(1-c)*(spatial@axis)[:, None]*axis
    return result


def orientations(groups, axes, copies=16, generators=(1, 3, 5, 7)):
    """Yield correlated leaf configurations, with the original first.

Histogram each configuration with the same history weight divided by
copies. Reconstruct jets and reapply cuts for every configuration. Do not
count these orientations as independent events in errors or bootstraps.
"""
    if copies < 1 or int(copies) != copies or len(groups) != 4 or len(axes) != 4:
        raise ValueError('Require four groups, four axes, and a positive integer copy count')
    if len(generators) != 4 or any(int(a) != a for a in generators):
        raise ValueError('Finite-group generators must be four integers')
    for index in range(int(copies)):
        if index == 0:
            yield np.concatenate([np.asarray(g, float).copy() for g in groups])
        else:
            yield np.concatenate([rotate_vectors(g, axis, 2*np.pi*index*a/copies)
                                  for g, axis, a in zip(groups, axes, generators)])

def candidate_tilt(pt, y3, y4, proposal):
    strata = np.searchsorted(proposal['pt_edges'], pt, side='right') - 1
    regions = np.searchsorted(proposal['rapidity_boundaries'],
                              np.sort(np.column_stack((y3, y4)), axis=1), side='right')
    cell = 5 * regions[:, 0] + regions[:, 1]
    tilt = np.asarray(proposal['tilt'])[np.clip(strata, 0, 9), cell]
    return strata, cell, tilt


def choose_candidates(mixture, pt, y3, y4, n, rng, proposal):
    strata, cell, tilt = candidate_tilt(pt, y3, y4, proposal)
    assert np.all(np.isfinite(tilt)) and np.all(tilt > 0)
    supported = np.flatnonzero(mixture > 0)
    assert len(supported) and np.all((strata[supported] >= 0) & (strata[supported] < 10))
    available = [s for s in range(10) if np.any((strata == s) & (mixture > 0))]
    assert n >= len(available)
    fractions = np.asarray(proposal['allocation'], float)[available]
    assert np.all(fractions > 0)
    raw = n * fractions / fractions.sum()
    counts = np.maximum(np.floor(raw).astype(int), 1)
    while counts.sum() > n:
        eligible = np.flatnonzero(counts > 1)
        counts[eligible[np.argmin(raw[eligible] - counts[eligible])]] -= 1
    while counts.sum() < n:
        counts[np.argmax(raw - counts)] += 1
    chosen, labels, coefficients = [], [], []
    norm = mixture.mean()
    for s, count in zip(available, counts):
        ids = np.flatnonzero((strata == s) & (mixture > 0))
        tilted = mixture[ids] * tilt[ids]
        z = tilted.sum()
        draw = rng.choice(ids, size=int(count), replace=True, p=tilted / z)
        chosen.extend(draw)
        labels.extend([s] * int(count))
        coefficients.extend(n * z / (len(mixture) * count * norm * tilt[draw]))
    chosen, labels = np.asarray(chosen), np.asarray(labels)
    return chosen, labels, np.asarray(coefficients), cell[chosen], tilt[chosen]


class TargetedHardSampler(AllChannelHardSampler):
    def __init__(self, *args, proposal=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.proposal = proposal or json.loads(
            (Path(__file__).parent / 'data' / 'precision_proposal.json').read_text()
        )

    def sample_mixture(self, n, *, candidates=100000, strata_edges=None, strata_fractions=None):
        if candidates < max(1000, 20 * n):
            raise ValueError('Too few hard candidates')
        assert np.array_equal(strata_edges, self.proposal['pt_edges'])
        np.testing.assert_allclose(strata_fractions, np.array(self.proposal['allocation']) / sum(self.proposal['allocation']))
        kin = self._candidate_kinematics(candidates)
        pp = self._candidate_integrand(kin, 1, 1, event_weighted=True)
        pm = self._candidate_integrand(kin, 1, -1, event_weighted=True)
        mixture = .5 * (pp + pm)
        if np.count_nonzero(mixture > 0) < 100:
            raise RuntimeError('Too few hard mixture candidates')
        chosen, labels, coefficients, cells, tilts = choose_candidates(
            mixture, kin[6], kin[7], kin[8], n, self.rng, self.proposal)
        events, wpp, wpm = [], [], []
        for i, coefficient in zip(chosen, coefficients):
            ch, h1, h2, h3, h4, wp, wm = self._draw_mixture_quantum_numbers(i, kin)
            events.append(self._event_from_state(i, kin, ch, h1, h2, h3, h4, (1, 1), mixture[i]))
            wpp.append(wp * coefficient)
            wpm.append(wm * coefficient)
        self.last_candidate_kinematics = dict(pt=kin[6].copy(), x1=kin[0].copy(), x2=kin[1].copy(),
            y3=kin[7].copy(), y4=kin[8].copy(), costheta=kin[2].copy(), accepted_jets=kin[11].copy())
        self.last_candidate_integrand_by_beam = {'pp': pp, 'pm': pm}
        self.last_selected_strata = labels
        self.last_strata_counts = np.bincount(labels, minlength=10)
        self.last_selected_cells = cells
        self.last_selected_tilts = tilts
        self.last_selected_indices = chosen
        return events, {'pp': np.asarray(wpp), 'pm': np.asarray(wpm)}, dict(
            candidates=candidates, mixture_cross_section_arb=float(mixture.mean()),
            mixture_cross_section_mc_error=float(mixture.std(ddof=1) / np.sqrt(candidates)),
            pp_cross_section_arb=float(pp.mean()), pm_cross_section_arb=float(pm.mean()),
            channel_count=len(self.channels), sampling_measure='Positive frozen hard-kinematic importance proposal')

_coarse_tilt = candidate_tilt
def combined_tilt(pt, y3, y4, proposal):
    strata, cells, coarse = _coarse_tilt(pt, y3, y4, proposal)
    boundaries = np.asarray(proposal['fine_rapidity_boundaries'])
    regions = np.searchsorted(boundaries, np.sort(np.column_stack((y3, y4)), axis=1), side='right')
    width = len(boundaries)+1
    fine_cells = width*regions[:, 0]+regions[:, 1]
    grid = np.asarray(proposal['fine_multiplier'])
    if grid.shape != (10, width*width) or not np.isfinite(grid).all() or np.any(grid <= 0):
        raise ValueError('Fine proposal must be finite and strictly positive everywhere')
    return strata, cells, coarse*grid[np.clip(strata, 0, 9), fine_cells]


candidate_tilt = combined_tilt
