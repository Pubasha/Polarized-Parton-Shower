# Polarized Parton Shower

Code, numerical results and figures for a helicity-resolved parton-shower framework for longitudinally polarized processes. The repository includes weighted and helicity-resolved final-state evolution, backward initial-state evolution, helicity-dependent hard scattering, and applications to inclusive jets and dijets in polarized proton–proton collisions.

The calculations are organized by study. Each calculation folder contains its own implementation, inputs, saved results and instructions for reproducing the analysis.

## Repository structure

| Folder | Contents |
| --- | --- |
| [Weighted_FSR](Weighted_FSR/) | Weighted polarized final-state shower and independent Mellin-space DGLAP evolution. Includes comparisons for quark and gluon initiators, evolution to 1 GeV, and three angular resolutions. |
| [Helicity_resolved_FSR](Helicity_resolved_FSR/) | Final-state showers with explicitly sampled helicities or propagated marginal helicity probabilities. Includes inclusive DGLAP comparisons and the event-level multiplicity study. |
| [HelicityResolved_FullShower](HelicityResolved_FullShower/) | Complete proton–proton events combining the helicity-dependent Born process, backward ISR and FSR. Includes anti-$k_T$ jet clustering, polarized and unpolarized inclusive-jet spectra, and the double-spin asymmetry compared with STAR data. |
| [Helicity Resolved PP_Dijet](Helicity%20Resolved%20PP_Dijet/) | Born and showered dijet invariant-mass asymmetries. Includes the STAR east-barrel–endcap, west-barrel–endcap and endcap–endcap selections, experimental inputs, and saved theory results. |
| [Ordering](Ordering/) | Comparisons of angular, transverse-momentum and virtuality-inspired prescriptions. FSR uses candidate selection in the chosen variable; ISR retains angular backward evolution with additional constraints. Results include inclusive-jet spectra and asymmetries, and dijet transverse imbalance. |
| [Global Recoil](Global%20Recoil/) | Comparison of the reference momentum reconstruction with an exactly four-momentum-conserving global recoil map applied to the recorded shower histories. Includes inclusive-jet and dijet observables. |


## Getting started

1. Choose the calculation folder for the observable of interest.
2. Read its `README.md` for the input settings and reproduction commands.
3. Install that folder's dependencies and run its analysis or plotting script from within the folder.


## Data and reproducibility

- **Inputs** include coupling and shower settings, PDF boundary inputs, evolved PDF tables, and experimental measurements where applicable.
- **Saved production data** contain batches, blocks or numerical summaries used by the analyses. The available level of detail varies by study and is documented in its README.
- **Results** contain figures and numerical outputs, including statistical uncertainties where evaluated.
- **Production scripts** generate new Monte Carlo samples. Plotting saved results usually does not require rerunning the shower.
