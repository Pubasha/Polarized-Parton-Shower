# Shower ordering prescriptions

This folder contains the generation, analysis and plotting codes for
paired comparisons of angular, transverse-momentum and virtuality-inspired
ordering. `results/` contains high statistics plots: polarized and
unpolarized inclusive-jet spectra, the double-spin asymmetry, and normalized
dijet transverse imbalance, plus absolute dijet spectra and their asymmetry.

The alternative prescriptions combine FSR candidate ordering with an additional
ISR constraint, while ISR retains angular backward evolution. `matter` in the saved
data denotes the virtuality-inspired prescription.

`data/input/` contains the PDF boundary input and the reusable evolved PDF table.
`data/generated/production/` contains 20,992 production blocks representing
2,686,976 common hard events, each showered with all three prescriptions.


Run commands from this folder.

## Installation

```sh
python3 -m pip install -r requirements.txt
```

## Reproduce the results

```sh
python3 analyze_results.py data/generated/production --output results/reproduced 
```

This verifies the production blocks and generates the inclusive-jet plots, normalized dijet transverse imbalance, and `dijet_qt_three_panel.pdf/png`: absolute unpolarized and polarized dijet spectra and their double-spin asymmetry. Bands show one-standard-error paired whole-block jackknife uncertainties, retaining numerator-denominator correlations. The absolute spectra include the saved block normalization and conversion to nb/GeV; they are not unit-normalized.

Add `--tex` for the manuscript fonts (requires `pdflatex` and `pdftoppm`). Choose a new output directory for each analysis run. The output `spectra.npz` includes `dijet_qt_unpolarized`, `dijet_qt_polarized`, `dijet_qt_ALL`, their `_se` arrays, and `qt_edges`.

## Generate a small test sample

```sh
python3 run_ordering.py --output data/generated/test --blocks 2 --seed 91273582 --prepare-only
python3 run_ordering.py --output data/generated/test --blocks 2 --seed 91273582 --workers 2
python3 run_ordering.py --output data/generated/test --blocks 2 --seed 91273582 --verify-complete
python3 analyze_results.py data/generated/test --output results/test_plots
```

## Build a PDF table
Generation uses the included table `data/input/pdf_cache_nnpdf361.npz` by default. To build a new table from the PDF boundary input:

```sh
python3 pdf_table_cache.py \
  --nx 361 --nz 384 --nt 513 \
  --output data/input/pdf_cache_rebuilt.npz
```

To use this table, add `--pdf-cache data/input/pdf_cache_rebuilt.npz` to each `run_ordering.py` command for a new run.

## What each file does

| File | Purpose |
| --- | --- |
| `kernels.py` | QCD splitting kernels and helicity transition probabilities. |
| `hard_amplitudes.py` | Helicity-dependent hard-scattering amplitudes. |
| `hard_process.py` | Samples hard momenta, flavors and helicities. |
| `variable_pdf_evolution.py` | PDF boundary helpers and variable-flavor helicity evolution. |
| `pdf_table_cache.py` | Builds and loads the evolved PDF tables. |
| `continuous_backward_rates.py` | Backward rate laws and continuous momentum-fraction sampling. |
| `isr.py` | Generates backward ISR histories and emitted sisters. |
| `fsr.py` | Final-state branching and helicity-sampling helpers. |
| `ordering_isr.py` | Angular ISR with additional transverse-momentum or virtuality-proxy constraints. |
| `ordering_fsr.py` | Candidate selection and daughter bounds for the FSR ordering prescriptions. |
| `shower_kinematics.py` | Reconstructs the parton four-momenta from the shower branchings. |
| `jet_clustering.py` | Clusters final partons into anti-kT jets. |
| `event_weights.py` | Calculates event weights for the proton-helicity combinations and reuses backward-evolution rates. |
| `run_ordering.py` | Generates common hard events and all three shower variants. |
| `analyze_results.py` | Calculates spectra, asymmetries, paired errors and plots. |

## Data and plots

| Path | Purpose |
| --- | --- |
| `data/input/boundary_bdssv24_nnpdf40mc_q0.npz` | Low-scale PDF boundary input. |
| `data/input/pdf_cache_nnpdf361.npz` | Evolved table used as input to generation; it is computed data. |
| `data/generated/production/` | Original cluster blocks and configuration for reproducing the analysis. |
| `data/generated/spectra.npz` | Final central values, errors and ratios. |
| `data/generated/report.json` | Event counts, uncertainty method and configuration identifier. |
| `results/jet_spectra.pdf` | Polarized and unpolarized spectra side by side, with ratios to angular ordering. |
| `results/ALL.pdf` | Inclusive-jet double-spin asymmetry. |
| `results/numerator.pdf` | Polarized inclusive-jet spectrum. |
| `results/denominator.pdf` | Unpolarized inclusive-jet spectrum. |
| `results/dijet_qt.pdf` | Normalized dijet transverse imbalance. |

| `results/dijet_qt_three_panel.pdf` | Absolute unpolarized/polarized dijet spectra and asymmetry, with correlated statistical bands. |
| `results/dijet_qt_three_panel.npz` | Numerical values and standard errors for the three-panel figure. |
