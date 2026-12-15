#!/usr/bin/env python
"""Two-component Mellin prediction for the singlet-effective weighted shower.

This is deliberately separate from ``Gluonic_jetff.py``.  The latter builds
the full flavour-resolved unpolarized-style boundary condition, for which
Sigma=2*Nf.  The weighted shower in ``MC Shower`` instead implements the
two-component (Sigma, g) evolution used in Polarized_Final_State_Shower.
"""

import os
from pathlib import Path
import numpy as np

from Gluonic_alphas import ALPHAS
from Gluonic_kernel import KERNELS
from Gluonic_dglap import DGLAP
from mellin import MELLIN


class SINGLET_JETFF:

    def __init__(self, mellin, nf=5):
        self.nf = nf
        self.mellin = mellin
        self.alphaS = ALPHAS(order=0)
        self.kernel = KERNELS(mellin, 'd1')
        self.dglap = DGLAP(mellin, self.alphaS, self.kernel)
        self.storage = {}

    def get_BC(self, final_component):
        """One terminal component for adjoint component-resolved evolution.

        ``final_component='q'`` measures a final Sigma/quark component and
        ``'g'`` measures a final gluon component.  Because the inherited
        DGLAP engine evolves K^T, the component selected here is a *final*
        state; the component read after evolution labels the initial parent.
        """
        zero = np.zeros(self.mellin.N.size, dtype=complex)
        one = np.ones(self.mellin.N.size, dtype=complex)

        q = np.zeros((2, self.mellin.N.size), dtype=complex)
        if final_component == 'q':
            q[0] = one
        elif final_component == 'g':
            q[1] = one
        else:
            raise ValueError("final_component must be 'q' or 'g'")

        vm, vp = {}, {}
        for k in [i**2 - 1 for i in range(1, 7)]:
            vm[k] = np.copy(zero)
            vp[k] = np.copy(zero)
        return {'vm': vm, 'vp': vp, 'qv': zero, 'q': q}

    def evolve(self, Q20, Q2, final_component):
        key = (Q20, final_component)
        if key not in self.storage:
            self.storage[key] = self.get_BC(final_component)
        self.LO = self.dglap.evolve(self.storage[key], Q20, Q2, self.nf)

    def get_component(self, z, Q20, Q2, parent, final_component):
        self.evolve(Q20, Q2, final_component)
        if parent == 'sigma':
            moment = self.LO['q'][0]
        elif parent == 'g':
            moment = self.LO['q'][1]
        else:
            raise ValueError("parent must be 'sigma' or 'g'")
        return self.mellin.invert(z, moment)

    def get_components(self, z, Q20, Q2, parent):
        """Return (final-quark component, final-gluon component)."""
        Jq = self.get_component(z, Q20, Q2, parent, 'q')
        Jg = self.get_component(z, Q20, Q2, parent, 'g')
        return Jq, Jg


def main():
    project_root = Path(__file__).resolve().parents[1]
    path_analytic = project_root / 'data/polarized_singlet/analytic'
    path_analytic.mkdir(parents=True, exist_ok=True)

    Q = 91.2
    R_values = [0.8, 0.6, 0.2]
    Z = np.linspace(0.001, 0.999, 1000)
    mellin = MELLIN(npts=16, c=2.0, phi=3.0*np.pi/4.0, shift=0)
    jetff = SINGLET_JETFF(mellin, nf=5)

    for R in R_values:
        Q20, Q2 = (Q*R)**2, Q**2
        sigma_components = np.array([
            jetff.get_components(z, Q20, Q2, 'sigma') for z in Z
        ])
        gluon_components = np.array([
            jetff.get_components(z, Q20, Q2, 'g') for z in Z
        ])

        J_sigma_q, J_sigma_g = sigma_components.T
        J_gluon_q, J_gluon_g = gluon_components.T
        J_sigma = J_sigma_q + J_sigma_g
        J_g = J_gluon_q + J_gluon_g

        np.save(
            str(path_analytic / ('analytic:Q%f:R%f:flavsigma:order0.npy' % (Q, R))),
            {
                'Z': Z, 'Jq': J_sigma_q, 'Jg': J_sigma_g, 'J': J_sigma,
                'R': R, 'Q': Q, 'flav': 'sigma', 'order': 0,
            },
        )
        np.save(
            str(path_analytic / ('analytic:Q%f:R%f:flavg:order0.npy' % (Q, R))),
            {
                'Z': Z, 'Jq': J_gluon_q, 'Jg': J_gluon_g, 'J': J_g,
                'R': R, 'Q': Q, 'flav': 'g', 'order': 0,
            },
        )


if __name__ == '__main__':
    main()
