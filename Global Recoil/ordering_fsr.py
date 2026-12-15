"""A bounded FSR ordering experiment with a common one-emission measure.

The published shower is not modified. This module reuses its exclusive
kernels, coupling clock, flavor thresholds, helicity sampling and spherical
map. Each parent gets a fresh marked Poisson point process in angular scale.
Among the allowed points we choose the largest requested ordering variable.
This is an exact Sudakov sampler in that variable. We then regenerate the
process for each new daughter state. We never sort an already generated tree.

All alternatives use the same angular support and physical k_perp cutoff.
The matter option uses the pair-mass ordering proxy Q and daughter bounds
Q_daughter < z_daughter Q_parent. It is inspired by the virtuality limits in
Cao and Majumder, arXiv:1712.10055, and is not the MATTER event generator.
There are no offshell daughters, medium effects or new recoil prescription.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import numpy as np

from fsr import FinalStateShower, FSRParticle, _draw_pair
from kernels import GLUON
from shower_kinematics import angle_from_ordering_scale, four_vector, paper_fsr_split


def splitting_scales(energy, root_energy, q_angle, z):
    """Return exact transverse momentum, pair mass and angle of our map."""
    theta = angle_from_ordering_scale(q_angle, root_energy)
    a = z * (1.0 - z)
    w = math.sin(theta / 2.0) ** 2
    denom = math.sqrt(1.0 - 4.0 * a * w)
    kt = energy * a * math.sin(theta) / denom
    mass = 2.0 * energy * math.sqrt(a * w)
    return kt, mass, theta


def log_measure_jacobian(ordering, z, theta):
    """d log(q_angle^2) / d log(v^2), useful for independent tests.

    The Poisson sampler already includes this Jacobian through its coordinate
    transformation, so it must not multiply the candidate weights again.
    """
    w = math.sin(theta / 2.0) ** 2
    a = z * (1.0 - z)
    if ordering == "angular":
        return 1.0
    if ordering == "matter":
        return 1.0 / (1.0 - w)
    if ordering == "kt":
        return (1.0 - 4.0 * a * w) / (1.0 - 2.0 * w + 4.0 * a * w * w)
    raise ValueError("Unknown ordering")


class OrderedFinalStateShower(FinalStateShower):
    """Helicity-resolved tree ordered in angle, physical k_perp or pair mass."""

    def __init__(self, pdf, *, ordering="angular", ktmin=1.01,
                 zmin=.03, nf=None, seed=2026100601):
        super().__init__(pdf, zmin=zmin, nf=nf, seed=seed)
        if ordering not in ("angular", "kt", "matter"):
            raise ValueError("ordering must be angular, kt or matter")
        if not np.isfinite(ktmin) or ktmin < 0:
            raise ValueError("Invalid transverse momentum cutoff")
        if not 0 < zmin < .5:
            raise ValueError("Invalid z cutoff")
        self.ordering = ordering
        self.ktmin = float(ktmin)

    def _value(self, q, kt, mass):
        return {"angular": q, "kt": kt, "matter": mass}[self.ordering]

    def candidate_points(self, pid, energy, root_energy, qstart, qcut):
        """Generate the complete finite Poisson process for this fixed parent.

        Marks use exclusive rates, including the identical-gluon symmetry
        factor already present in the original FSR. A point is a possible
        first branching of this parent, not an additional physical emission.
        """
        origin = float(self.pdf.tau(qcut))
        remaining = float(self.pdf.tau(qstart)) - origin
        points = []
        while remaining > 0:
            remaining = self._draw_split_time(pid, remaining, origin)
            if remaining <= 0:
                break
            q = float(self.pdf.q_from_tau(origin + remaining))
            if pid != GLUON:
                z = float(self._sample_qg())
                daughter_pids = (GLUON, int(pid))
            else:
                nf = self._active_nf(remaining, origin)
                if self.rng.random() < self.rgg / (self.rgg + nf * self.rqq1):
                    z = float(self._sample_gg())
                    daughter_pids = (GLUON, GLUON)
                else:
                    z = float(self._sample_qq())
                    flavor = int(self.rng.integers(1, nf + 1))
                    daughter_pids = (flavor, -flavor)
            kt, mass, theta = splitting_scales(energy, root_energy, q, z)
            points.append(dict(q=q, kt=kt, mass=mass, theta=theta, z=z,
                               daughter_pids=daughter_pids))
            if len(points) > 100000:
                raise RuntimeError("Unexpected Poisson process size")
        return points

    def select_point(self, points, upper):
        """Largest allowed mark, or no emission with its full Sudakov weight."""
        allowed = [p for p in points if p["kt"] >= self.ktmin
                   and self._value(p["q"], p["kt"], p["mass"]) < upper]
        return max(allowed, key=lambda p: self._value(p["q"], p["kt"], p["mass"])) if allowed else None

    def shower(self, pid, h, energy, qstart, *, qcut=None, root_label="",
               root_four_vector=None):
        if qcut is None:
            qcut = self.pdf.q0
        energy, qstart, qcut = map(float, (energy, qstart, qcut))
        if energy <= 0 or qstart > energy * (1 + 1e-12):
            raise ValueError("Require positive energy and qstart <= root energy")
        if h not in (-1, 1):
            raise ValueError("Invalid root helicity")
        if root_four_vector is None:
            root_four_vector = four_vector(energy, (0., 0., 1.))
        if abs(root_four_vector[0] - energy) > 2e-10 * max(1., energy):
            raise ValueError("Root energy does not match four-vector")
        if qcut < self.pdf.q0:
            raise ValueError("Cutoff outside the existing coupling table")
        event_key = int(self.rng.integers(0, 2**63))
        root_kt, root_mass, _ = splitting_scales(energy, energy, qstart, .5)
        initial_upper = self._value(qstart, root_kt, root_mass)
        records = []
        proposal_count = 0

        def evolve(pid, h, E, vector, upper, qbirth, mother, path):
            nonlocal proposal_count
            index = len(records)
            records.append(None)
            if len(records) > 10000:
                raise RuntimeError("Unexpected tree size")
            local_rng = np.random.default_rng(np.random.SeedSequence(
                [event_key & 0xffffffff, event_key >> 32, *path]))
            saved_rng = self.rng
            self.rng = local_rng
            try:
                points = (self.candidate_points(pid, E, energy, qstart, qcut)
                          if qstart > qcut and E > self.zmin * energy else [])
                proposal_count += len(points)
                chosen = self.select_point(points, upper)
                if chosen is not None:
                    h1, h2 = _draw_pair(local_rng, pid, h,
                                        chosen["daughter_pids"][0], chosen["z"])
                    phi = float(local_rng.uniform(-np.pi, np.pi))
            finally:
                self.rng = saved_rng
            if chosen is None:
                record = asdict(FSRParticle(index, mother, int(pid), int(h), E,
                                            qbirth, None, (), tuple(vector),
                                            None, None, None))
                record.update(ordering_upper=upper, ordering_split=None,
                              kt_split=None, pair_mass=None)
            else:
                z = chosen["z"]
                v = self._value(chosen["q"], chosen["kt"], chosen["mass"])
                p1, p2, diagnostics = paper_fsr_split(vector, z, chosen["theta"], phi)
                bounds = (z * v, (1 - z) * v) if self.ordering == "matter" else (v, v)
                children = []
                for j, (cp, ch, fraction, cv, bound) in enumerate(zip(
                        chosen["daughter_pids"], (h1, h2), (z, 1-z), (p1, p2), bounds)):
                    children.append(evolve(cp, ch, fraction * E, cv, bound,
                                           chosen["q"], index, path + (j + 1,)))
                record = asdict(FSRParticle(index, mother, int(pid), int(h), E,
                                            qbirth, chosen["q"], tuple(children),
                                            tuple(vector), z, chosen["theta"], phi))
                record.update(ordering_upper=upper, ordering_split=v,
                              kt_split=chosen["kt"], pair_mass=chosen["mass"],
                              longitudinal_deficit=diagnostics["longitudinal_momentum_deficit"])
            records[index] = record
            return index

        evolve(int(pid), int(h), energy, tuple(map(float, root_four_vector)),
               initial_upper, qstart, None, ())
        leaves = [p for p in records if not p["daughters"]]
        if abs(sum(p["energy"] for p in leaves) - energy) > 2e-10 * max(1., energy):
            raise RuntimeError("Tree violates energy-fraction sum")
        return dict(label=root_label, qstart=qstart, qcut=qcut, root_energy=energy,
                    ordering=self.ordering, ktmin=self.ktmin, zmin=self.zmin,
                    energy_stop_fraction=self.zmin, candidate_points=proposal_count,
                    coupling_scale="angular_q", threshold_scale="angular_q",
                    initial_ordering_upper=initial_upper, particles=records)
