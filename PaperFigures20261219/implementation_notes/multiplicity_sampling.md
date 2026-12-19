# Multiplicity sampling and the preserved numerical results

This companion note retains the material removed from Appendix A.4 in v17.
It documents the saved multiplicity sample. No events, plotted values, or
uncertainties have changed. The main text presents the equivalent physical-rate
formulation with a weight only at each branching.

## Proposal coverage

A polarized parton weight and a weight for a helicity-summed event are different
objects. For the channel \(g\to q\bar q\), the polarized proposal is
\[
G(z)=N_fT_R|2z-1|,
\]
whereas the helicity-summed target is
\[
P(z)=N_fT_R[z^2+(1-z)^2].
\]
The proposal vanishes at equal energy sharing, where the target is nonzero.
For the unmixed proposal, the local contribution to the second moment of a
branching weight is, up to finite normalization factors,
\[
\mathbb E_G[(w_b^{\mathrm{vert}})^2]\propto
\int_\epsilon^{1-\epsilon} dz\,G(z)
\left[\frac{P(z)}{G(z)}\right]^2
=\int_\epsilon^{1-\epsilon} dz\,\frac{P(z)^2}{G(z)}.
\]
Near \(z=1/2\), this behaves as \(\int dz/|2z-1|\) and diverges
logarithmically. The mean remains finite because its integrand is \(P(z)\).

The mixture used for multiplicity is
\[
G^{(N)}=(1-\eta)G+\eta P,\qquad \eta=0.9.
\]
It obeys \(G^{(N)}\geq\eta P\), and therefore
\(P^2/G^{(N)}\leq P/\eta\). The equal-sharing contribution to the
second moment is finite. This proposal changes the sampling distribution,
not the target helicity-summed history distribution.

## Sampling rate in the saved events

Define the channel-integrated proposal and target rates by
\[
A_a^{(N)}=\sum_\ell\int_\epsilon^{1-\epsilon}dz\,G^{(N)}_{a\ell}(z),
\qquad
V_a=\sum_\ell\int_\epsilon^{1-\epsilon}dz\,P_{a\ell}^{\mathrm{excl}}(z).
\]
The saved weighted points and error bars in the multiplicity figure were
generated with branching times sampled at rate \(A_a^{(N)}\).
Each branching vertex carried \(P_{a\ell}^{\mathrm{excl}}/G^{(N)}_{a\ell}\).
Every active parton also carried
\[
\exp[(A_a^{(N)}-V_a)\Delta t]
\]
over each fixed-flavor interval of duration \(\Delta t\), including its
last no-branching interval. This is the ratio of target and proposal survival
probabilities.

In the main-text formulation, both waiting times and parent selection use
\(V_a\). The channel and momentum fraction are sampled from
\(G^{(N)}_{a\ell}(z)\,dz/A_a^{(N)}\), and each vertex instead carries
\[
\frac{A_a^{(N)}}{V_a}
\frac{P_{a\ell}^{\mathrm{excl}}(z)}{G^{(N)}_{a\ell}(z)}.
\]
The survival probabilities then cancel. Both formulations recover the same
target history distribution, but they need not have the same sampling
variance. The manuscript retains the error bars of the saved events. It does
not substitute an estimated variance for the alternative sampling algorithm.
