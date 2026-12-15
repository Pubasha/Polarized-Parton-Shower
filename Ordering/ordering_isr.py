"""Additional ordering constraints on the positive angular backward ISR.

The PDF evolution clock is unchanged. Alternative histories decrease both
the original angular scale and the selected transverse or virtuality proxy.
This is a doubly ordered exploratory prescription, not a reordering of the
PDF evolution equation and not an implementation of MATTER ISR.

Every rejected proposal is retained. Proton-spin likelihoods refer to this
augmented history, whose marginal over rejections is the vetoed shower.
"""
from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np

from isr import ContinuousBackwardISR
from continuous_backward_rates import CONTINUOUS_MARK_MEASURE
from isr import ISRVertex
from kernels import sister_pid, sample_sister_helicity
from shower_kinematics import beam_lightcone_isr_split, four_vector
from continuous_backward_rates import inverse_linear_cdf

def lower_z(q, upper, ordering):
    if ordering == 'kt':
        return max(0., 1.-upper/(2.*q))
    if ordering == 'matter':
        return max(0., 1.-(upper/(2.*q))**2)
    return 0.


def restricted_table(law, time, H, zlo):
    """Endpoint grid and parent densities in the original logit measure."""
    low = max(float(law.z[0]), zlo)
    high = float(law.z[-1])
    if low >= high:
        raise RuntimeError('Heavy matching has no allowed conversion marks')
    left = math.log(low)-math.log1p(-low)
    points = np.r_[left, law.eta[law.eta > left]]
    if len(points) < 2:
        raise RuntimeError('Empty heavy matching interval')
    nodes = law.mark_weights(time, H)
    values = np.asarray([np.interp(points, law.eta, row) for row in nodes])
    return points, values


def prepare_threshold_tail(law, now, target, upper, ordering, gap_fraction=1e-9,
                           relative_tolerance=1e-7):
    """Return a common switch surface, or None outside heavy matching.

    A cutoff above the threshold uses ordinary finite-interval evolution.
    No limiting tail is needed or introduced in that case.
    """
    if ordering == 'angular' or abs(law.pid) not in (4, 5):
        return None
    zero = np.flatnonzero(np.all(law.rho == 0., axis=0) & (law.times < now))
    if not len(zero):
        return None
    index = int(zero[-1])
    if index+1 >= len(law.times):
        return None
    t0 = float(law.times[index])
    if target > t0:
        return None
    interval = float(law.times[index+1]-t0)
    slopes = law.rho[:, index+1]/interval
    if np.any(slopes <= 0) or not np.all(np.isfinite(slopes)):
        raise RuntimeError('Unsupported heavy matching slopes')
    q0 = float(law.pdf.q_from_tau(t0))
    z0 = lower_z(q0, upper, ordering)
    eta, plus = restricted_table(law, t0, 1, z0)
    eta_other, minus = restricted_table(law, t0, -1, z0)
    if not np.array_equal(eta, eta_other):
        raise RuntimeError('Proton-dependent threshold switch support')
    nodes = np.asarray([plus, minus])
    cells = .5*(nodes[:, :, :-1]+nodes[:, :, 1:])*np.diff(eta)
    gains = cells.sum(axis=(1, 2))
    if np.any(gains <= 0) or not np.all(np.isfinite(gains)):
        raise RuntimeError('Zero heavy matching conversion gain')
    # The integral of the absolute nodal difference bounds the L1 mark
    # change. The extra support strip is included, not silently discarded.
    for attempt in range(12):
        delta = gap_fraction*interval*10.**(-attempt)
        switch = t0+delta
        if switch <= t0:
            raise RuntimeError('Threshold approximation cannot be verified in floating point')
        z1 = lower_z(float(law.pdf.q_from_tau(switch)), upper, ordering)
        bounds = []
        for i, H in enumerate((1, -1)):
            finite_nodes = law.mark_weights(switch, H)
            values = np.asarray([np.interp(eta, law.eta, row) for row in finite_nodes])
            change = np.abs(values-nodes[i])
            l1 = float(np.sum(.5*(change[:, :-1]+change[:, 1:])*np.diff(eta)))
            l1 += law.mark_integral(t0, H, max(float(law.z[0]), z0),
                                   max(float(law.z[0]), z1))
            bounds.append(l1/gains[i])
        if max(bounds) <= relative_tolerance:
            return dict(t0=t0, switch=switch, q0=q0, slopes=slopes,
                        eta=eta, nodes=nodes, cells=cells, gains=gains,
                        coefficients=gains/slopes, gain_l1_relative_bound=bounds,
                        gap_fraction=gap_fraction, relative_tolerance=relative_tolerance)
    raise RuntimeError('Heavy threshold limiting-tail tolerance failed')


def draw_threshold_tail(rng, law, setup, now, H):
    """Sample the normalized limiting law and its opposite-H likelihood."""
    i = law.index(H)
    j = 1-i
    cfrom, cto = setup['coefficients'][i], setup['coefficients'][j]
    if not now > setup['t0']:
        raise RuntimeError('Threshold log-gap state was already lost')
    exponential = float(rng.exponential())
    logarithmic_step = exponential/cfrom
    log_gap = math.log(now-setup['t0'])-logarithmic_step
    cells = setup['cells'][i]
    cumulative = np.cumsum(cells.ravel())
    total = float(cumulative[-1])
    pick = min(float(rng.random())*total, float(np.nextafter(total, 0.)))
    flat = int(np.searchsorted(cumulative, pick, side='right'))
    parent, cell = np.unravel_index(flat, cells.shape)
    previous = float(cumulative[flat-1]) if flat else 0.
    fraction = (pick-previous)/float(cells[parent, cell])
    nodes = setup['nodes']
    local = inverse_linear_cdf(min(1., max(0., fraction)),
                              nodes[i, parent, cell], nodes[i, parent, cell+1])
    eta = float(setup['eta'][cell]+local*np.diff(setup['eta'])[cell])
    z = 1./(1.+math.exp(-eta))
    gfrom = float((1.-local)*nodes[i, parent, cell]+local*nodes[i, parent, cell+1])
    gto = float((1.-local)*nodes[j, parent, cell]+local*nodes[j, parent, cell+1])
    survival = float((cfrom-cto)*logarithmic_step)
    mark = (-math.inf if gto == 0. else
            math.log(gto/gfrom)+math.log(setup['slopes'][i]/setup['slopes'][j]))
    pid, hp = law.parents[parent]
    if abs(pid) in (4, 5):
        raise RuntimeError('Threshold tail failed to convert the inactive heavy state')
    metadata = dict(threshold_tail=True, log_gap=log_gap,
        threshold_time=setup['t0'], exponential=exponential,
        C_from=float(cfrom), C_to=float(cto),
        slope_from=float(setup['slopes'][i]), slope_to=float(setup['slopes'][j]),
        frozen_mark_gain_from=gfrom, frozen_mark_gain_to=gto,
        gain_l1_relative_bound=list(setup['gain_l1_relative_bound']),
        limiting_kinematic_scale=setup['q0'],
        log_opposite_survival=survival, log_opposite_mark=mark)
    return pid, hp, z, survival+mark, metadata





CONSTRAINED_PATH_LAW = 'continuous-angular-plus-ordering-augmented-v1'


def ordering_scale(q, z, ordering):
    """Beam-sister transverse momentum or its spacelike-collinear proxy.

    kappa is not the inherited-relative transverse momentum called q_perp
    in the original map. The virtuality proxy squared is kappa^2/(1-z).
    """
    if not q > 0 or not 0 < z < 1:
        raise ValueError('Invalid branching scale or fraction')
    if ordering == 'angular':
        return float(q)
    if ordering == 'kt':
        return 2.*q*(1.-z)
    if ordering == 'matter':
        return 2.*q*math.sqrt(1.-z)
    raise ValueError('Unknown ISR ordering constraint')


class ConstrainedOrderingISR(ContinuousBackwardISR):
    """Exact proposal thinning with an audited augmented spin likelihood.

    A checked logarithmic-gap limit handles heavy matching below numerical
    scale resolution. No density floor or ordering exceptions are used.
    """
    def __init__(self, pdf, *, ordering='angular', threshold_gap_fraction=1e-9,
                 threshold_tolerance=1e-7, **kwargs):
        if ordering not in ('angular', 'kt', 'matter'):
            raise ValueError('Unknown ISR ordering constraint')
        super().__init__(pdf, **kwargs)
        self.ordering = ordering
        self.threshold_gap_fraction = float(threshold_gap_fraction)
        self.threshold_tolerance = float(threshold_tolerance)
        if not 0 < self.threshold_gap_fraction < 1e-3 or not 0 < self.threshold_tolerance < 1e-3:
            raise ValueError('Invalid threshold approximation controls')

    def shower_leg(self, pid, h, x, qhard, *, beam, H, qcut=None):
        if beam not in (1, 2) or H not in (-1, 1) or h not in (-1, 1):
            raise ValueError('Invalid beam or helicity')
        if qcut is None:
            qcut = self.pdf.q0
        now = float(self.pdf.tau(qhard))
        target = float(self.pdf.tau(qcut))
        if target < 0 or now < target or not self.pdf.edges[0] <= x < 1:
            raise ValueError('Invalid ISR scale or x range')
        hard_pid, hard_h, hard_x = pid, h, x
        child_p = four_vector(x*self.beam_energy, (0., 0., 1. if beam == 1 else -1.))
        hard_p = tuple(child_p)
        upper = float(qhard if self.ordering == 'angular' else 2.*qhard)
        vertices, proposals = [], []
        log_likelihood = 0.
        law = None
        setup = None
        while now > target+1e-14:
            if law is None:
                law = self.rate_law(pid, h, x)
                setup = prepare_threshold_tail(law, now, target, upper, self.ordering,
                    self.threshold_gap_fraction, self.threshold_tolerance)
            if law.value(now, H)[0] <= 0:
                raise RuntimeError('Current ISR state has zero density')
            before = now
            tail_metadata = {}
            if setup is not None and now <= setup['switch']:
                parent, hp, z, tail_ratio, tail_metadata = draw_threshold_tail(
                    self.rng, law, setup, now, H)
                split = setup['t0']
                q = setup['q0']
                survival = tail_metadata['log_opposite_survival']
                mark_ratio = tail_metadata['log_opposite_mark']
                log_likelihood += tail_ratio
            else:
                floor = max(target, setup['switch']) if setup is not None else target
                split = law.draw_time(self.rng, floor, now, H)
                lower = floor if split is None else split
                survival = law.integral(lower, now, H)-law.integral(lower, now, -H)
                log_likelihood += survival
                if split is None:
                    proposals.append(dict(time_upper=before, time_lower=floor,
                        child_pid=pid, child_h=h, child_x=x, emission=False,
                        threshold_switch=bool(setup is not None and floor > target),
                        log_opposite_survival=float(survival)))
                    if setup is not None and floor > target:
                        now = floor
                        continue
                    break
                parent, hp, z, mark_ratio = law.draw_mark(self.rng, split, H)
                log_likelihood += mark_ratio
                q = float(self.pdf.q_from_tau(split))
            if not target <= split < now:
                raise RuntimeError('ISR scale failed to decrease near a density threshold')
            value = ordering_scale(q, z, self.ordering)
            accepted = bool(value <= upper)
            proposals.append(dict(time_upper=before, time_lower=split,
                child_pid=pid, child_h=h, child_x=x, emission=True,
                parent_pid=parent, parent_h=hp, z=z, q=q,
                ordered_scale=value, ordering_upper=upper, accepted=accepted,
                log_opposite_survival=float(survival),
                log_opposite_mark=float(mark_ratio)))
            proposals[-1].update(tail_metadata)
            if tail_metadata and not accepted:
                raise RuntimeError('Frozen threshold mark violated its ordering support')
            now = split
            if len(proposals) > 10000:
                raise RuntimeError('ISR proposal limit reached, possible threshold trap')
            if not accepted:
                continue
            xp = x/z
            sis = sister_pid(pid, parent)
            hs = sample_sister_helicity(self.rng, pid, h, parent, hp, z)
            xs = (1.-z)*xp
            phi = float(self.rng.uniform(-np.pi, np.pi))
            parent_p, sister_p, kin = beam_lightcone_isr_split(child_p, z, q, phi, beam=beam)
            vertex = asdict(ISRVertex(beam, q, parent, hp, xp, pid, h, x, sis, hs,
                xs, z, kin['theta'], phi, tuple(parent_p), tuple(child_p), tuple(sister_p),
                kin['q_perp'], kin['transverse_residual'], kin['large_lightcone_residual'],
                kin['small_lightcone_deficit']))
            vertex.update(ordered_scale=value, ordering_upper=upper,
                          beam_sister_kt=2.*(1.-z)*q)
            vertices.append(vertex)
            if abs(xp-x-xs) > 2e-12 or xp > 1.+1e-12 or min(x, xs) <= 0:
                raise RuntimeError('Invalid ISR longitudinal fractions')
            pid, h, x = parent, hp, xp
            child_p, upper, law = parent_p, value, None
            if len(vertices) > 1000:
                raise RuntimeError('Runaway ISR history')
        # Density must be positive at the terminal scale. This detects an
        # unresolved heavy-flavor conversion even when a time gap rounded off.
        terminal = self.rate_law(pid, h, x)
        if terminal.value(target, H)[0] <= 0:
            raise RuntimeError('Terminal ancestor is inactive at the shower cutoff')
        if math.isnan(log_likelihood):
            raise RuntimeError('Undefined augmented spin likelihood')
        return dict(beam=beam, proton_helicity=H, hard_pid=hard_pid,
            hard_helicity=hard_h, hard_x=hard_x, hard_p=hard_p,
            ancestor_pid=pid, ancestor_helicity=h, ancestor_x=x, ancestor_p=child_p,
            qhard=float(qhard), qcut=float(qcut), vertices=vertices,
            proposals=proposals, veto_count=sum(p.get('accepted') is False for p in proposals),
            log_opposite_proton_likelihood=float(log_likelihood),
            path_law=CONSTRAINED_PATH_LAW, mark_measure=CONTINUOUS_MARK_MEASURE,
            ordering=self.ordering, ordering_kind='additional-to-angular',
            heavy_matching_exceptions=0,
            threshold_tail_count=sum(p.get('threshold_tail', False) for p in proposals),
            threshold_gap_fraction=self.threshold_gap_fraction,
            threshold_tolerance=self.threshold_tolerance, nz=self.nz, eps=self.eps)

    def proton_helicity_log_likelihood_ratio(self, history, H_from, H_to):
        if H_from not in (-1, 1) or H_to not in (-1, 1):
            raise ValueError('Invalid helicity')
        if history.get('path_law') != CONSTRAINED_PATH_LAW or 'proposals' not in history:
            raise ValueError('Requires the full augmented proposal history')
        if H_from == H_to:
            return 0.
        sign = 1. if H_from == history['proton_helicity'] else -1.
        return sign*history['log_opposite_proton_likelihood']
