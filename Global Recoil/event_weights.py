"""Exact hidden-helicity marginalization for recorded backward-ISR histories.

The recorded path contains flavors, scales and quadrature z marks.  Its
sampled parton and sister helicities are deliberately ignored here.  For each
possible hard-child helicity, this module sums every compatible intermediate
helicity assignment using the transition matrices of the implemented
positive-quadrature process and its complete survival factors.
"""


from __future__ import annotations


import math


from collections import OrderedDict


from itertools import product


import numpy as np


from hard_amplitudes import unpolarized_me2


from hard_process import polarized_me2


from continuous_backward_rates import retained_law_array_bytes


HELICITIES = (1, -1)


_NO_CACHE = object()


class BoundedLawCache:
    """Event-local LRU with a conservative cap on retained array bytes."""
    def __init__(self, laws=(), max_bytes=32*1024**2, borrowed=None):
        self.max_bytes=max(0,int(max_bytes));self.array_bytes=0
        self._laws=OrderedDict()
        # The ISR controller separately caps borrowed proposal arrays. Fetch
        # them on demand so early path states do not evict later proposals
        # before their first use during the forward path traversal.
        self._borrowed={} if borrowed is None else borrowed
        for key,law in laws:self[key]=law

    def get(self,key):
        item=self._laws.get(key)
        if item is None:
            law=self._borrowed.get(key)
            if law is not None:self[key]=law
            return law
        self._laws.move_to_end(key)
        return item[0]

    def __setitem__(self,key,law):
        size=retained_law_array_bytes(law)
        if size>self.max_bytes:return
        previous=self._laws.pop(key,None)
        if previous is not None:self.array_bytes-=previous[1]
        while self._laws and self.array_bytes+size>self.max_bytes:
            _,(_,old_size)=self._laws.popitem(last=False)
            self.array_bytes-=old_size
        self._laws[key]=(law,size);self.array_bytes+=size


def _rate_law(isr, pid, h, x, law_cache):
    """Return one event-local rate law, or rebuild it for the reference path."""
    if law_cache is _NO_CACHE:
        return isr.rate_law(pid, h, x)
    key = (int(pid), int(h), float(x))
    law = law_cache.get(key)
    if law is None:
        opposite = law_cache.get((int(pid), -int(h), float(x)))
        if opposite is not None and getattr(isr, "exact_speedups", False):
            law = isr.rate_law(pid, h, x, shared=opposite)
        else:
            law = isr.rate_law(pid, h, x)
        law_cache[key] = law
    return law


def hard_initial_weights(event, pdf, beam2_helicity):
    """m_H(h1,h2;K), with outgoing helicities summed and no extra average."""
    if beam2_helicity not in HELICITIES:
        raise ValueError("beam helicity must be +/-1")
    pids = (event.pid1, event.pid2, event.pid3, event.pid4)
    alpha = float(pdf.alpha_s(event.q))
    unpol = float(unpolarized_me2(pids, event.shat, event.that, event.uhat, alpha))
    pol = float(polarized_me2(pids, event.shat, event.that, event.uhat, alpha))
    result = np.zeros((2, 2), float)
    for i, h1 in enumerate(HELICITIES):
        f1 = float(pdf.density(event.pid1, h1, event.x1, event.q, 1))
        for j, h2 in enumerate(HELICITIES):
            f2 = float(pdf.density(event.pid2, h2, event.x2, event.q,
                                   beam2_helicity))
            result[i, j] = f1 * f2 * max(0.0, unpol + h1 * h2 * pol)
    if np.any(result < 0) or not np.all(np.isfinite(result)):
        raise FloatingPointError("invalid hard-helicity contribution")
    return result


def _logsumexp(values):
    values = np.asarray(values, float)
    maximum = float(np.max(values))
    if maximum == -np.inf:
        return -np.inf
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def _log_Z_from_densities(event, pdf, beam2_helicity, l1, l2):
    """Assemble Z after the two path-density vectors have been computed."""
    hard = hard_initial_weights(event, pdf, beam2_helicity)
    terms = []
    for i, j in product(range(2), repeat=2):
        if hard[i, j] > 0 and np.isfinite(l1[i]) and np.isfinite(l2[j]):
            terms.append(math.log(hard[i, j]) + l1[i] + l2[j])
    return _logsumexp(terms) if terms else -np.inf


from scipy.special import logsumexp


from ordering_isr import CONSTRAINED_PATH_LAW, prepare_threshold_tail, ConstrainedOrderingISR


def proposal_log_matrix(proposal, history, isr, H, cache):
    """Return log transition weights, with rows after and columns before.

    Ordinary marks use dt dlogit(z). A threshold tail uses dlog(delta)
    dlogit(z), retaining its sampled logarithmic gap even under underflow.
    Both measures are common to all hidden helicities.
    """
    p = proposal
    pid, x = int(p['child_pid']), float(p['child_x'])
    low, high = float(p['time_lower']), float(p['time_upper'])
    matrix = np.full((2, 2), -np.inf)
    for j, h in enumerate(HELICITIES):
        law = _rate_law(isr, pid, h, x, cache)
        if p.get('threshold_tail', False):
            # All rejected proposals in this limiting interval have already
            # been integrated out by the frozen controller.
            setup = prepare_threshold_tail(law, high, float(isr.pdf.tau(history['qcut'])),
                float(p['ordering_upper']), history['ordering'],
                history['threshold_gap_fraction'], history['threshold_tolerance'])
            if setup is None or setup['t0'] != p['threshold_time'] or high > setup['switch']:
                raise ValueError('Hidden helicity does not share the recorded tail support')
            k = law.index(H)
            step = math.log(high-setup['t0'])-float(p['log_gap'])
            eta = math.log(p['z'])-math.log1p(-p['z'])
            for i, hp in enumerate(HELICITIES):
                parent = (int(p['parent_pid']), hp)
                if parent not in law.parents:
                    continue
                row = law.parents.index(parent)
                gain = float(np.interp(eta, setup['eta'], setup['nodes'][k, row]))
                if gain > 0:
                    matrix[i, j] = (-setup['coefficients'][k]*step
                                    +math.log(gain/setup['slopes'][k]))
            continue
        survival = -law.integral(low, high, H)
        if not p['emission']:
            matrix[j, j] = survival
            continue
        values = np.asarray([law.transition_density(low, H, (int(p['parent_pid']), hp),
                                                    float(p['z'])) for hp in HELICITIES])
        if np.any(values < 0) or not np.all(np.isfinite(values)):
            raise ValueError('Invalid hidden transition density')
        if p['accepted']:
            live = values > 0
            matrix[live, j] = survival+np.log(values[live])
        elif values.sum() > 0:
            # A vetoed mark is observed, but its parent helicity is not.
            # There is no transition of the persistent child helicity.
            matrix[j, j] = survival+math.log(float(values.sum()))
    return matrix


def leg_log_densities(history, isr, H=1, cache=None):
    """Log path densities for both initial helicities after summing the rest."""
    if history.get('path_law') != CONSTRAINED_PATH_LAW or 'proposals' not in history:
        raise ValueError('Complete augmented ordering history required')
    if H not in HELICITIES:
        raise ValueError('Invalid proton helicity')
    cache = BoundedLawCache() if cache is None else cache
    state = np.full((2, 2), -np.inf)
    np.fill_diagonal(state, 0.)
    for proposal in history['proposals']:
        matrix = proposal_log_matrix(proposal, history, isr, H, cache)
        state = logsumexp(matrix[:, :, None]+state[None, :, :], axis=1)
    return logsumexp(state, axis=0)


class CachedOrderingISR(ConstrainedOrderingISR):
    """Retain at most 32 MiB of proposal arrays per event-local controller."""

    def __init__(self, *args, **kwargs):
        self.proposal_laws = BoundedLawCache()
        super().__init__(*args, **kwargs)

    def rate_law(self, pid, h, x, *, shared=None):
        key = (int(pid), int(h), float(x))
        law = self.proposal_laws.get(key)
        if law is None:
            law = super().rate_law(pid, h, x, shared=shared)
            self.proposal_laws[key] = law
        return law


class _BorrowedLaws:
    def __init__(self, isrs):
        self.isrs = isrs

    def get(self, key):
        for isr in self.isrs:
            law = isr.proposal_laws.get(key)
            if law is not None:
                return law
        return None


def cached_marginalized_spin_score(event, histories, pdf, isrs,
                                  explicit_parity=False):
    """Use the frozen matrix estimator with bounded borrowed proposal laws."""
    # The two legs have identical PDF and numerical rate-law configuration.
    if any(isr.pdf is not pdf for isr in isrs):
        raise ValueError('Borrowed laws require the same PDF object')
    if len({(isr.nz, isr.eps, isr.exact_speedups) for isr in isrs}) != 1:
        raise ValueError('Borrowed laws require identical rate-law settings')
    cache = BoundedLawCache(borrowed=_BorrowedLaws(isrs))
    first = leg_log_densities(histories[0], isrs[0], 1, cache)
    second = leg_log_densities(histories[1], isrs[1], 1, cache)
    opposite = (leg_log_densities(histories[1], isrs[1], -1, cache)
                if explicit_parity else second[::-1])
    zpp = _log_Z_from_densities(event, pdf, 1, first, second)
    zpm = _log_Z_from_densities(event, pdf, -1, first, opposite)
    if not np.isfinite(np.logaddexp(zpp, zpm)):
        raise ValueError('Zero support under both beam targets')
    return float(np.tanh(.5*(zpp-zpm)))


