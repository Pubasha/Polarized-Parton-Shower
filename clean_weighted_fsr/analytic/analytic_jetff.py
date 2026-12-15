
from pathlib import Path
import importlib
import sys

import numpy as np


ANALYTIC_DIR = Path(__file__).resolve().parent / "engine"
# Both implementations intentionally have a file named params.py.  Temporarily
# hide the variable-flavour shower module while importing the existing analytic
# stack, then restore it.  The imported analytic modules retain their own
# reference to Analytic/params.py.
_local_params = sys.modules.pop("params", None)
sys.path.insert(0, str(ANALYTIC_DIR))
try:
    jetff_module = importlib.import_module("Gluonic_jetff")
    JETFF = jetff_module.JETFF
    analytic_params = jetff_module.par
finally:
    sys.path.pop(0)
    if _local_params is not None:
        sys.modules["params"] = _local_params


class VARIABLE_FLAVOUR_JETFF(JETFF):
    """JETFF with automatic 3/4/5-flavour matching at mc and mb.
    """

    _new_flavour = {4: ("c", "cb"), 5: ("b", "bb")}

    def _ascending_segments(self, q20, q2):
        low = q20**0.5
        high = q2**0.5
        boundaries = [low]
        boundaries.extend(
            mass for mass in (analytic_params.mc, analytic_params.mb)
            if low < mass < high
        )
        boundaries.append(high)
        result = []
        for segment_low, segment_high in zip(boundaries[:-1], boundaries[1:]):
            midpoint2 = segment_low * segment_high
            nf = self.alphaS.get_Nf(midpoint2)
            result.append((segment_low**2, segment_high**2, nf))
        return result

    def _activate_frozen_heavy_measurement(self, result, nf):
        """Set q_h=qbar_h=1 at the threshold and rebuild the flavour basis."""
        quarks = {
            "u": np.copy(result["u"]),
            "d": np.copy(result["d"]),
            "s": np.copy(result["s"]),
            "c": np.copy(result["c"]),
            "b": np.copy(result["b"]),
        }
        antiquarks = {
            "u": np.copy(result["ub"]),
            "d": np.copy(result["db"]),
            "s": np.copy(result["sb"]),
            "c": np.copy(result["cb"]),
            "b": np.copy(result["bb"]),
        }
        flavour, antiflavour = self._new_flavour[nf]
        one = np.ones(self.mellin.N.size, dtype=complex)
        quarks[flavour] = one
        antiquarks[flavour] = one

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
            np.zeros(self.mellin.N.size, dtype=complex),
            np.zeros(self.mellin.N.size, dtype=complex),
        )

    def evolve(self, Q20, Q2, L=0, final_state="inclusive"):
        low_nf = self.alphaS.get_Nf(Q20)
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
