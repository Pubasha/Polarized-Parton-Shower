"""Stable LO fixed-helicity DGLAP kernels and exclusive splitting metadata.

The universal convention in this directory is

    K(child, h_child <- parent, h_parent; z),

where the tagged child carries fraction ``z`` of the parent longitudinal
momentum.  The same physical real kernels enter the space-like PDF evolution
and the time-like one-particle inclusive evolution at LO, but their matrix
placement differs.  Keeping child and parent in every function call prevents
the q<-g / g<-q transposition error.
"""
from __future__ import annotations

import numpy as np

CF = 4.0 / 3.0
CA = 3.0
TR = 0.5
GLUON = 21
PIDS = (-3, -2, -1, 1, 2, 3, 21)


def is_quark(pid: int) -> bool:
    return int(pid) != GLUON


def channel_exists(child: int, parent: int) -> bool:
    if is_quark(child):
        return parent in (child, GLUON)
    return parent == GLUON or is_quark(parent)


def unpolarized_real(child: int, parent: int, z):
    z = np.asarray(z, dtype=float)
    if is_quark(child) and parent == child:
        return CF * (1.0 + z * z) / (1.0 - z)
    if is_quark(child) and parent == GLUON:
        return TR * (z * z + (1.0 - z) ** 2)
    if child == GLUON and is_quark(parent):
        return CF * (1.0 + (1.0 - z) ** 2) / z
    if child == GLUON and parent == GLUON:
        return 2.0 * CA * (
            z / (1.0 - z) + (1.0 - z) / z + z * (1.0 - z)
        )
    return np.zeros_like(z)


def polarized_real(child: int, parent: int, z):
    z = np.asarray(z, dtype=float)
    if is_quark(child) and parent == child:
        return CF * (1.0 + z * z) / (1.0 - z)
    if is_quark(child) and parent == GLUON:
        return TR * (2.0 * z - 1.0)
    if child == GLUON and is_quark(parent):
        return CF * (2.0 - z)
    if child == GLUON and parent == GLUON:
        return 2.0 * CA * (1.0 / (1.0 - z) - 2.0 * z + 1.0)
    return np.zeros_like(z)


def helicity_real(child: int, hc: int, parent: int, hp: int, z):
    """Return nonnegative (P + hc*hp*DeltaP)/2 in stable factored form."""
    if hc not in (-1, 1) or hp not in (-1, 1):
        raise ValueError("helicities must be +/-1")
    z = np.asarray(z, dtype=float)
    same = hc == hp
    if is_quark(child) and parent == child:
        return unpolarized_real(child, parent, z) if same else np.zeros_like(z)
    if is_quark(child) and parent == GLUON:
        return TR * (z * z if same else (1.0 - z) ** 2)
    if child == GLUON and is_quark(parent):
        return CF * (np.ones_like(z) if same else (1.0 - z) ** 2) / z
    if child == GLUON and parent == GLUON:
        if same:
            return CA * (1.0 + z**4) / (z * (1.0 - z))
        return CA * (1.0 - z) ** 3 / z
    return np.zeros_like(z)


def sister_pid(child: int, parent: int) -> int:
    """Physical sister in parent -> tagged child + sister."""
    if is_quark(parent):
        if child == parent:
            return GLUON
        if child == GLUON:
            return parent
    elif child == GLUON:
        return GLUON
    elif is_quark(child):
        return -child
    raise ValueError(f"forbidden splitting child={child}, parent={parent}")


def joint_relative_weights(child: int, parent: int, z: float) -> np.ndarray:
    """Weights for (hc/hp, hs/hp) = (++,+-,-+,--).

    These are squared LO collinear amplitudes with a common channel factor
    removed.  Marginalizing the sister exactly reproduces ``helicity_real``.
    """
    if is_quark(parent) and child == parent:       # q -> q(z) g(1-z)
        return np.array([1.0, z * z, 0.0, 0.0])
    if is_quark(parent) and child == GLUON:        # q -> g(z) q(1-z)
        return np.array([1.0, 0.0, (1.0-z) ** 2, 0.0])
    if parent == GLUON and is_quark(child):        # g -> q(z) qbar(1-z)
        return np.array([0.0, z * z, (1.0-z) ** 2, 0.0])
    if parent == GLUON and child == GLUON:         # g -> g(z) g(1-z)
        return np.array([1.0, z**4, (1.0-z) ** 4, 0.0])
    raise ValueError("forbidden channel")


def sample_sister_helicity(
    rng: np.random.Generator, child: int, hc: int, parent: int, hp: int, z: float
) -> int:
    """Sample sister helicity conditional on already-known parent and child."""
    rel = joint_relative_weights(child, parent, z)
    possibilities = []
    weights = []
    for index, weight in enumerate(rel):
        child_ratio = 1 if index < 2 else -1
        sister_ratio = 1 if index % 2 == 0 else -1
        if hc == child_ratio * hp and weight > 0:
            possibilities.append(sister_ratio * hp)
            weights.append(weight)
    if not weights:
        raise RuntimeError("zero conditional daughter-helicity probability")
    weights = np.asarray(weights) / np.sum(weights)
    return int(rng.choice(possibilities, p=weights))


def exclusive_rates(zmin: float, nf: int = 3) -> tuple[float, float, float]:
    """Integrated q->qg, g->gg and summed g->qqbar exclusive rates."""
    lo, hi = zmin, 1.0-zmin
    fq = lambda z: 2*np.log(z)-2*z+0.5*z*z
    fgg = lambda z: np.log(z)-np.log(1-z)-2*z+0.5*z*z-z**3/3
    fqq = lambda z: 2*z**3/3-z*z+z
    return (
        CF*(fq(hi)-fq(lo)),
        CA*(fgg(hi)-fgg(lo)),
        nf*TR*(fqq(hi)-fqq(lo)),
    )
