from dataclasses import dataclass
import numpy as np

import params as par


@dataclass(frozen=True)
class EvolutionSegment:
    high: float
    low: float
    nf: int
    alpha_high: float
    alpha_low: float
    shower_time: float


def evolve_alpha(alpha_initial, mu_initial, mu_final, nf):
    """One-loop running inside an interval with fixed ``nf``."""
    inverse = 1.0 / alpha_initial
    inverse += par.beta0(nf) / (2.0 * np.pi) * np.log(mu_final / mu_initial)
    if inverse <= 0.0:
        raise ValueError("scale lies at or below the one-loop Landau pole")
    return 1.0 / inverse


def alpha_s(mu):
    if mu <= 0.0:
        raise ValueError("mu must be positive")

    if mu >= par.mb:
        return evolve_alpha(par.alphaSMZ, par.MZ, mu, 5)

    alpha_mb = evolve_alpha(par.alphaSMZ, par.MZ, par.mb, 5)
    if mu >= par.mc:
        return evolve_alpha(alpha_mb, par.mb, mu, 4)

    alpha_mc = evolve_alpha(alpha_mb, par.mb, par.mc, 4)
    return evolve_alpha(alpha_mc, par.mc, mu, 3)


def AlphasIntegralLO(mu_high, mu_low, nf):
    if not 0.0 < mu_low <= mu_high:
        raise ValueError("require 0 < mu_low <= mu_high")
    a_high = alpha_s(mu_high)
    a_low = alpha_s(mu_low)
    return 2.0 / par.beta0(nf) * np.log(a_low / a_high)


def evolution_segments(q, qr):
    if not 0.0 < qr < q:
        raise ValueError("require 0 < Q_R < Q")

    boundaries = [float(q)]
    boundaries.extend(mass for mass in (par.mb, par.mc) if qr < mass < q)
    boundaries.append(float(qr))

    result = []
    for high, low in zip(boundaries[:-1], boundaries[1:]):
        # The geometric midpoint cannot lie on a matching boundary.
        nf = par.active_flavours(np.sqrt(high * low))
        result.append(
            EvolutionSegment(
                high=high,
                low=low,
                nf=nf,
                alpha_high=alpha_s(high),
                alpha_low=alpha_s(low),
                shower_time=AlphasIntegralLO(high, low, nf),
            )
        )
    return result


if __name__ == "__main__":
    for segment in evolution_segments(91.2, 1.0):
        print(segment)

