"""Inclusive-jet and dijet-imbalance measurements for the recoil study."""
import numpy as np

PT_EDGES = np.array([8., 12., 16., 22., 30., 45.])

QT_EDGES = np.array([0., .5, 1., 2., 3., 5., 8., 12., 20., 40., 200.])

STRATA = np.array([3., 8., 12., 20., 35., 100.])

GEV2_TO_NB = 389379.3721

def jet_observables(jets):
    """Return inclusive counts and one dijet value, including all qT tails."""
    accepted = sorted((j for j in jets if abs(j.eta) < 1. and j.pt >= 8.),
                      key=lambda j: j.pt, reverse=True)
    pt = np.histogram([j.pt for j in accepted], PT_EDGES)[0].astype(float)
    qt, acoplanarity = np.nan, np.nan
    if len(accepted) >= 2 and accepted[0].pt > 12. and accepted[1].pt > 8.:
        first, second = accepted[:2]
        qt = float(np.hypot(first.px + second.px, first.py + second.py))
        separation = abs(np.arctan2(np.sin(first.phi-second.phi),
                                    np.cos(first.phi-second.phi)))
        acoplanarity = float(np.pi-separation)
    return pt, qt, acoplanarity, len(accepted), sum(j.pt > PT_EDGES[-1] for j in accepted)
