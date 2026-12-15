"""Exact global recoil on frozen angular shower histories.

Evolution labels and all sampling probabilities are unchanged. ISR is
reconstructed in descending angular scale across the two beams. FSR follows
in descending angular scale across all active trees. A common Lorentz map
moves every spectator. All internal physical momenta may be reconstructed
from the final descendants, independently of the stored evolution labels.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

from shower_kinematics import transverse_basis


def mass2(p):
    p = np.asarray(p)
    return p[..., 0]**2-np.sum(p[..., 1:]**2, axis=-1)


def dot(p, q):
    return p[0]*q[0]-np.dot(p[1:], q[1:])


def lorentz_recoil(vectors, before, after):
    """Apply the covariant equal-mass map from the proposed derivation.

    Lambda p = p - 2(U+V)((U+V).p)/(U+V)^2 + 2V(U.p)/U^2.
    The difference form below avoids subtracting large nearly equal terms
    when V approaches U. A single null spectator is mapped directly.
    """
    rows = np.asarray(vectors, dtype=np.longdouble).reshape(-1, 4)
    u, v = np.asarray(before, np.longdouble), np.asarray(after, np.longdouble)
    if u[0] <= 0 or v[0] <= 0:
        raise ValueError('Nonfuture recoil total')
    m2 = dot(u, u)
    if abs(m2-dot(v, v)) > 3e-10*max(u[0]**2, v[0]**2, 1.):
        raise ValueError('Recoil totals have different invariant masses')
    if len(rows) == 1 and abs(m2) < 1e-10*u[0]**2:
        return np.asarray(v[None, :], float)
    if m2 <= 0:
        raise ValueError('Nonpositive multi-particle recoil mass')
    delta = v-u
    w = v+u
    up = rows[:, 0]*u[0]-rows[:, 1:]@u[1:]
    dp = rows[:, 0]*delta[0]-rows[:, 1:]@delta[1:]
    ud = dot(u, delta)
    g = up/m2
    coefficient = (ud*g-dp)/(2*m2+ud)
    out = rows+np.outer(g, delta)+np.outer(coefficient, w)
    return np.asarray(out, float)


def exact_fsr(vectors, index, z, theta, phi):
    """Replace one massless emitter by two daughters with global recoil."""
    rows = np.asarray(vectors, float)
    p = rows[index]
    spectators = np.delete(rows, index, axis=0)
    if len(spectators) == 0 or not 0 < z < 1 or not 0 <= theta < math.pi:
        raise ValueError('Invalid FSR map support')
    R = spectators.sum(axis=0)
    Q = p+R
    axis = p[1:]/np.linalg.norm(p[1:])
    sine, cosine = math.sin(theta), math.cos(theta)
    A = 4*z*(1-z)*math.sin(theta/2)**2
    d = math.sqrt(1-A)
    B = Q[0]-d*(Q[1:]@axis)
    C = dot(Q, p)
    discriminant = B*B-2*A*C
    if discriminant < -3e-11*Q[0]**2:
        raise ValueError('Unphysical FSR discriminant')
    energy = 2*C/(B+math.sqrt(max(0., discriminant)))
    e1, e2 = transverse_basis(axis)
    transverse = math.cos(phi)*e1+math.sin(phi)*e2
    n1 = ((z+(1-z)*cosine)*axis+(1-z)*sine*transverse)/d
    n2 = (((1-z)+z*cosine)*axis-z*sine*transverse)/d
    daughters = np.array([np.r_[z*energy, z*energy*n1],
                          np.r_[(1-z)*energy, (1-z)*energy*n2]])
    pair = daughters.sum(axis=0)
    moved = lorentz_recoil(spectators, R, Q-pair)
    residual = daughters.sum(axis=0)+moved.sum(axis=0)-Q
    return daughters, moved, dict(discriminant=discriminant,
        pair_mass2=mass2(pair), energy=energy,
        relative_residual=float(np.max(np.abs(residual))/max(Q[0], 1.)))


def exact_isr(vectors, incoming, beam, z, q, phi):
    """Preserve subsystem mass, beam-collinear ancestors and beam angle."""
    incoming = np.asarray(incoming, float)
    a = incoming[beam]/z
    b = incoming[1-beam]
    S = 2*dot(a, b)
    r = 4*q*q/S
    alpha = (1-z)/(1+r)
    beta = (1-z)*r/(1+r)
    kappa = 2*alpha*q
    k = alpha*a+beta*b+np.array([0., kappa*math.cos(phi), kappa*math.sin(phi), 0.])
    K = incoming.sum(axis=0)
    Knew = a+b-k
    moved = lorentz_recoil(vectors, K, Knew)
    updated = incoming.copy()
    updated[beam] = a
    residual = moved.sum(axis=0)+k-updated.sum(axis=0)
    return moved, k, updated, dict(alpha=alpha, beta=beta, kappa=kappa,
        zeta=1-alpha, virtuality=-beta*S,
        relative_residual=float(np.max(np.abs(residual))/max(a[0]+b[0], 1.)))


def reconstruct_isr(event, histories):
    """Return exact roots in the same indexed order as the baseline roots."""
    incoming = np.array([[100*event.x1, 0., 0., 100*event.x1],
                         [100*event.x2, 0., 0., -100*event.x2]])
    current = np.asarray([event.p3, event.p4], float)
    identities = [0, 1]
    vertices = []
    root = 2
    for beam, history in enumerate(histories):
        for v in history['vertices']:
            vertices.append((float(v['q']), beam, root, v))
            root += 1
    maximum = 0.
    minimum_virtuality = 0.
    for _, beam, root, vertex in sorted(vertices, key=lambda row: (-row[0], row[2])):
        if not np.isclose(incoming[beam, 0]/100, vertex['child_x'], rtol=3e-12):
            raise ValueError('Backward history was not traversed in causal order')
        current, k, incoming, diagnostics = exact_isr(
            current, incoming, beam, vertex['z'], vertex['q'], vertex['phi'])
        current = np.vstack((current, k))
        identities.append(root)
        maximum = max(maximum, diagnostics['relative_residual'])
        minimum_virtuality = min(minimum_virtuality, diagnostics['virtuality'])
    result = np.empty_like(current)
    result[np.asarray(identities)] = current
    if not all(np.isclose(incoming[i, 0]/100, histories[i]['ancestor_x'], rtol=3e-12)
               for i in (0, 1)):
        raise ValueError('Ancestor fraction mismatch')
    return result, incoming.sum(axis=0), maximum, minimum_virtuality


def reconstruct_fsr(trees, roots):
    """Replay unchanged marks through an event-wide decreasing-angle record.

    Every root and descendant retains its baseline evolution energy label.
    This is an exact push-forward of the unchanged history distribution.
    No history is selected, dropped, or reweighted using the final kinematics.
    """
    current = np.asarray(roots, float).copy()
    identities = [(i, 0) for i in range(len(trees))]
    branches = [(float(p['q_split']), it, int(p['id']), p)
                for it, tree in enumerate(trees) for p in tree['particles'] if p['daughters']]
    maximum = 0.
    for _, it, ip, p in sorted(branches, key=lambda row: (-row[0], row[1], row[2])):
        index = identities.index((it, ip))
        daughters, moved, diagnostics = exact_fsr(
            current, index, p['split_z'], p['split_theta'], p['split_phi'])
        current = np.vstack((moved, daughters))
        identities.pop(index)
        identities.extend((it, int(child)) for child in p['daughters'])
        maximum = max(maximum, diagnostics['relative_residual'])
    mass_error = float(np.max(np.abs(mass2(current))/np.maximum(1., current[:, 0]**2)))
    if np.min(current[:, 0]) <= 0 or not np.all(np.isfinite(current)):
        raise ValueError('Nonfuture FSR leaf')
    return current, maximum, mass_error


def reconstruct(event, histories, trees, *, fsr=True):
    roots, incoming, isr_residual, minimum_virtuality = reconstruct_isr(event, histories)
    if fsr:
        leaves, fsr_residual, shell_error = reconstruct_fsr(trees, roots)
    else:
        leaves, fsr_residual = roots, 0.
        shell_error = float(np.max(np.abs(mass2(leaves))/np.maximum(1., leaves[:, 0]**2)))
    event_error = float(np.max(np.abs(leaves.sum(axis=0)-incoming))/max(1., incoming[0]))
    if max(event_error, isr_residual, fsr_residual, shell_error) > 2e-8:
        raise ValueError(f'Exact recoil validation failed: {event_error, isr_residual, fsr_residual, shell_error}')
    return leaves, np.array([event_error, isr_residual, fsr_residual, shell_error, minimum_virtuality])
