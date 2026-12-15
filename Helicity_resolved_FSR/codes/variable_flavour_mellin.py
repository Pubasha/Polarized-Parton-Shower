"""Piecewise Mellin evolution matching the variable-flavor explicit shower.

The underlying Mellin engine is shared with the weighted final-state project.
This wrapper changes only the threshold treatment.  Evolution proceeds upward
from Q0 to Q in constant-Nf intervals.  For an all-quark terminal measurement,
the charm and bottom measurement components are activated at their thresholds.
This is the adjoint counterpart of retaining, but no longer showering, heavy
quarks when the downward Monte Carlo crosses those thresholds.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np


ANALYTIC_DIR = Path(__file__).resolve().parents[1] / "analytic/engine"

if not ANALYTIC_DIR.is_dir():
    raise FileNotFoundError(
        "The Mellin engine was not found at " + str(ANALYTIC_DIR)
    )

# The analytic stack uses absolute local imports such as ``import params``.
# Put its directory first only while importing it, then leave the imported
# modules holding their correct analytic-module references.
_previous_params = sys.modules.pop("params", None)
sys.path.insert(0, str(ANALYTIC_DIR))
try:
    _jetff_module = importlib.import_module("Gluonic_jetff")
    JETFF = _jetff_module.JETFF
    analytic_params = _jetff_module.par
finally:
    sys.path.pop(0)
    if _previous_params is not None:
        sys.modules["params"] = _previous_params


class VariableFlavourJetFunction(JETFF):
    """Full-flavor polarized jet function with 3/4/5-flavor matching."""

    _new_flavour = {4: ("c", "cb"), 5: ("b", "bb")}

    def _ascending_segments(self, q20: float, q2: float):
        low = np.sqrt(float(q20))
        high = np.sqrt(float(q2))
        if not 0.0 < low < high:
            raise ValueError("require 0 < Q0^2 < Q^2")

        boundaries = [low]
        boundaries.extend(
            mass
            for mass in (analytic_params.mc, analytic_params.mb)
            if low < mass < high
        )
        boundaries.append(high)

        segments = []
        for segment_low, segment_high in zip(boundaries[:-1], boundaries[1:]):
            midpoint2 = segment_low * segment_high
            nf = int(self.alphaS.get_Nf(midpoint2))
            segments.append((segment_low**2, segment_high**2, nf))
        return segments

    def _activate_frozen_heavy_measurement(self, result, nf: int):
        """Set the newly active q_h and qbar_h terminal responses to unity."""
        quarks = {
            flavor: np.copy(result[flavor])
            for flavor in ("u", "d", "s", "c", "b")
        }
        antiquarks = {
            flavor: np.copy(result[antiflavor])
            for flavor, antiflavor in (
                ("u", "ub"),
                ("d", "db"),
                ("s", "sb"),
                ("c", "cb"),
                ("b", "bb"),
            )
        }
        flavor, antiflavor = self._new_flavour[nf]
        one = np.ones(self.mellin.N.size, dtype=complex)
        quarks[flavor] = one
        antiquarks[flavor] = one

        zero = np.zeros(self.mellin.N.size, dtype=complex)
        return self.get_flav_comp(
            result["g"],
            quarks["u"] + antiquarks["u"],
            quarks["u"] - antiquarks["u"],
            quarks["d"] + antiquarks["d"],
            quarks["d"] - antiquarks["d"],
            quarks["s"] + antiquarks["s"],
            quarks["s"] - antiquarks["s"],
            quarks["c"] + antiquarks["c"],
            quarks["c"] - antiquarks["c"],
            quarks["b"] + antiquarks["b"],
            quarks["b"] - antiquarks["b"],
            zero,
            zero,
        )

    def evolve(self, Q20, Q2, L=0, final_state="inclusive"):
        low_nf = int(self.alphaS.get_Nf(Q20))
        storage_key = (Q20, final_state, "variable-flavour-frozen-heavy")
        if storage_key not in self.storage:
            original_nf = self.nf
            self.nf = low_nf
            try:
                boundary = self.get_BC(0, Q20, L, final_state)
            finally:
                self.nf = original_nf
            self.storage[storage_key] = {"LO": boundary}

        result = self.storage[storage_key]["LO"]
        previous_nf = low_nf
        for low2, high2, nf in self._ascending_segments(Q20, Q2):
            if nf > previous_nf and final_state in ("quarks", "inclusive"):
                for activated_nf in range(previous_nf + 1, nf + 1):
                    result = self._activate_frozen_heavy_measurement(
                        result, activated_nf
                    )
            result = self.dglap.evolve(result, low2, high2, nf)
            previous_nf = nf
        self.LO = result

