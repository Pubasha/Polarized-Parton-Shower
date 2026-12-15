"""Beam-helicity event weights for spin-blind jet measurements.

The hard-only/FSR term uses helicity_averaged_hard_weights. The ISR-dependent
term uses marginalized_beam_weights, summing unobserved ISR helicities and
including every survival interval. These are two parts of one estimator.
"""
import math
from collections import OrderedDict
from itertools import product
import numpy as np
from hard_amplitudes import unpolarized_me2
from hard_process import polarized_me2
from continuous_backward_rates import retained_law_array_bytes

HELICITIES = (1, -1)

class BoundedLawCache:
    """Event-local LRU with a conservative cap on retained array bytes."""
    def __init__(self, laws=(), max_bytes=32*1024**2, borrowed=None):
        self.max_bytes=max(0,int(max_bytes));self.array_bytes=0
        self._laws=OrderedDict()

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



def _survival(isr, pid, x, low, high, proton_helicity, law_cache):
    """Diagonal survival probabilities for child helicities (+,-)."""
    values = []
    for h in HELICITIES:
        hazard = _rate_law(isr, pid, h, x, law_cache).integral(low, high,
                                                               proton_helicity)
        values.append(0.0 if math.isinf(hazard) else math.exp(-hazard))
    return np.asarray(values, float)



def transition_matrix(isr, child_pid, child_x, parent_pid, z, tau,
                      proton_helicity, law_cache=None):
    """Return R[parent helicity, child helicity] for one recorded mark.

    ``mark_weights / rho_child`` is the combined waiting-time/mark density.
    it contains the positive dz quadrature weight, helicity kernel and
    parent rho.  There is no additional 1/z and no alpha_s factor because
    evolution time is d tau = alpha_s/(2 pi) d ln Q^2.
    """
    if law_cache is None:
        law_cache = {}
    result = np.zeros((2, 2), float)
    for ihb, hb in enumerate(HELICITIES):
        law = _rate_law(isr, child_pid, hb, child_x, law_cache)
        continuous = getattr(law, "transition_density", None)
        if continuous is not None:
            # A continuous law declares its mark measure and evaluates the
            # unnormalized transition intensity directly at the recorded z.
            for iha, ha in enumerate(HELICITIES):
                result[iha, ihb] = continuous(tau, proton_helicity,
                                            (int(parent_pid), ha), float(z))
            continue
        if not len(law.z):
            continue
        iz = int(np.argmin(np.abs(law.z - z)))
        if abs(float(law.z[iz]) - float(z)) > 2e-12 * max(1.0, abs(float(z))):
            raise ValueError("recorded z is not a mark of this quadrature law")
        rho_child, _ = law.value(tau, proton_helicity)
        if rho_child == 0:
            continue
        weights = law.mark_weights(tau, proton_helicity)
        for iha, ha in enumerate(HELICITIES):
            try:
                ip = law.parents.index((int(parent_pid), ha))
            except ValueError:
                continue
            result[iha, ihb] = float(weights[ip, iz]) / rho_child
    if np.any(result < 0) or not np.all(np.isfinite(result)):
        raise FloatingPointError("invalid backward transition matrix")
    return result



def _leg_log_densities(history, isr, proton_helicity, law_cache):
    """Log L_(H,h)(Omega_leg) for starting h=(+,-).

    Each column is rescaled independently after every matrix product.  A
    genuinely unsupported history is represented by ``-inf``. No PDF floor
    or clipping is introduced.
    """
    if proton_helicity not in HELICITIES:
        raise ValueError("proton helicity must be +/-1")
    qcut = float(history["qcut"])
    previous_tau = float(isr.pdf.tau(history["qhard"]))
    current_pid = int(history["hard_pid"])
    current_x = float(history["hard_x"])
    vectors = np.eye(2, dtype=float)
    logs = np.zeros(2, float)

    for vertex in history["vertices"]:
        split_tau = float(isr.pdf.tau(vertex["q"]))
        vectors *= _survival(isr, current_pid, current_x, split_tau,
                             previous_tau, proton_helicity, law_cache)[:, None]
        matrix = transition_matrix(isr, current_pid, current_x,
                                   int(vertex["parent_pid"]), float(vertex["z"]),
                                   split_tau, proton_helicity, law_cache)
        vectors = matrix @ vectors
        scales = vectors.sum(axis=0)
        live = scales > 0
        vectors[:, live] /= scales[live]
        logs[live] += np.log(scales[live])
        logs[~live] = -np.inf
        vectors[:, ~live] = 0.0
        current_pid = int(vertex["parent_pid"])
        current_x = float(vertex["parent_x"])
        previous_tau = split_tau

    target_tau = float(isr.pdf.tau(qcut))
    vectors *= _survival(isr, current_pid, current_x, target_tau,
                         previous_tau, proton_helicity, law_cache)[:, None]
    scales = vectors.sum(axis=0)
    result = np.full(2, -np.inf)
    live = scales > 0
    result[live] = logs[live] + np.log(scales[live])
    return result



def leg_log_densities(history, isr, proton_helicity, law_cache=None):
    """Cached log path densities. ``law_cache`` may be shared across legs/H."""
    return _leg_log_densities(history, isr, proton_helicity,
                              {} if law_cache is None else law_cache)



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



def beam_weights_from_logZ(log_z_pp, log_z_pm, total_weight):
    """Normalize two target path densities against their equal-mixture law."""
    if not np.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("positive finite total hard importance weight required")
    logs = np.asarray([log_z_pp, log_z_pm], float)
    normalizer = float(np.logaddexp(logs[0], logs[1]))
    if not np.isfinite(normalizer):
        raise RuntimeError("recorded path has zero support under both targets")
    weights = total_weight * np.exp(logs - normalizer)
    # Force only the last rounding operation to obey the exact balance.
    weights[1] = total_weight - weights[0]
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise FloatingPointError("invalid marginalized beam weights")
    return float(weights[0]), float(weights[1])



def marginalized_beam_weights(event, record, pdf, isr, total_weight):
    """Return (W_pp,W_pm) under the frozen equal-beam hard/path proposal."""
    # One ephemeral event-local cache is shared by both legs and both target
    # beam configurations. It cannot affect shower state or later events.
    borrow = getattr(isr, "proposal_law_cache", None)
    borrowed = {} if borrow is None else borrow(record["isr"])
    cache = (BoundedLawCache(borrowed=borrowed)
             if getattr(isr, "exact_speedups", False) else borrowed)
    try:
        l1 = leg_log_densities(record["isr"][0], isr, 1, cache)
        l2pp = leg_log_densities(record["isr"][1], isr, 1, cache)
        # Every hidden helicity is summed. Reversing all of them maps a
        # negative proton to a positive proton with reversed starting h.
        # No sampled helicity or random stream enters this identity.
        l2pm = (l2pp[::-1] if getattr(isr, "exact_speedups", False) else
                leg_log_densities(record["isr"][1], isr, -1, cache))
        return beam_weights_from_logZ(
            _log_Z_from_densities(event, pdf, 1, l1, l2pp),
            _log_Z_from_densities(event, pdf, -1, l1, l2pm), total_weight)
    finally:
        release = getattr(isr, "release_proposal_laws", None)
        if release is not None:release(record["isr"])



def helicity_averaged_hard_weights(event,pdf,wpp,wpm):
    """Conditional weights at fixed phase space AND four hard flavours.

    The diagonal LO FSR geometry is independent of every helicity label:
    its exclusive rates, z and azimuth laws do not depend on parent h.
    Sum the 16 hard helicities analytically for that part of the observable.
    The actual event keeps its sampled helicities for ISR and spin-resolved
    observables; these averaged weights are only for spin-blind hard-FSR jets.
    """
    from hard_amplitudes import unpolarized_me2
    from hard_process import polarized_me2
    pids=(event.pid1,event.pid2,event.pid3,event.pid4)
    alpha=float(pdf.alpha_s(event.q))
    u=unpolarized_me2(pids,event.shat,event.that,event.uhat,alpha)
    d=polarized_me2(pids,event.shat,event.that,event.uhat,alpha)
    f1,d1=pdf.unpolarized_and_polarized(event.pid1,event.x1,event.q)
    f2,d2=pdf.unpolarized_and_polarized(event.pid2,event.x2,event.q)
    asymmetry=(d1/f1)*(d2/f2)*(d/u)
    if abs(asymmetry)>1+1e-12:raise ValueError('invalid conditional hard asymmetry')
    factor=.5*(wpp+wpm)
    return factor*(1+asymmetry),factor*(1-asymmetry)
