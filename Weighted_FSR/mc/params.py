
import numpy as np


RFmax = np.pi / 2.0
Zmin = 5.0e-5

alphaSMZ = 0.1187
MZ = 91.2
CF = 4.0 / 3.0
CA = 3.0

mc = 1.51
mb = 4.92

MAX_NF = 5
MIN_NF = 3


def active_flavours(mu):
    """Number of massless active flavours at the scale ``mu`` in GeV."""
    if mu >= mb:
        return 5
    if mu >= mc:
        return 4
    return 3


def beta0(nf):
    """One-loop beta-function coefficient."""
    return 11.0 / 3.0 * CA - 2.0 / 3.0 * nf

