# Helicity-resolved shower with global recoil

This standalone folder compares the reference shower momentum reconstruction with exact global recoil using the same angular-ordered branchings. It contains event generation, jet clustering, analysis and plotting codes.

`data/` contains the PDF inputs and generated production summaries. `results/` contains the polarized and unpolarized jet spectra, their combined figure, the double-spin asymmetry and the dijet transverse-momentum imbalance. The three-panel `recoil_dijet_qt_three_panel.pdf/png` shows the absolute unpolarized spectrum, polarized spectrum, and their asymmetry versus dijet imbalance.

Run the commands below from this folder.

## Installation

```sh
python3 -m pip install -r requirements.txt
```


## Reproduce the included plots

To plot directly from the saved numerical summary:

```sh
python3 analyze_results.py data/production --summary-only --output results/replotted
```

To check all production blocks and recalculate the results and uncertainties:

```sh
python3 analyze_results.py data/production --bootstrap 2000 --output results/reproduced
```

The sample contains 65,536 blocks with 128 paired events each, for a total of 8,388,608 events. The analysis retains correlations between the two recoil prescriptions. Numerical outputs are saved in `data/production/analysis/`; `--output` selects the plot directory. Full analysis replaces the saved numerical summary and block estimates; plotting alone leaves them unchanged.

## Generate a small test sample

```sh
python3 pdf_table_cache.py --nx 361 --nz 384 --nt 513 \
  --output data/pdf_cache_nnpdf361.npz

python3 run_recoil.py --output data/test --blocks 4 \
  --events-per-block 32 --seed 921128902 --prepare-only

python3 run_recoil.py --output data/test --blocks 4 \
  --events-per-block 32 --seed 921128902 --workers 1

python3 analyze_results.py data/test --validation-sample \
  --bootstrap 200 --output results/test
```

## Files

| File | Purpose |
|---|---|
| `kernels.py` | Supplies LO splitting kernels and helicity transition rules. |
| `hard_amplitudes.py` | Calculates helicity-dependent Born amplitudes. |
| `hard_process.py` | Samples hard-scattering flavours, helicities and momenta. |
| `variable_pdf_evolution.py` | Evolves helicity PDFs with variable active flavours. |
| `pdf_table_cache.py` | Builds, saves and loads evolved PDF tables for event generation. |
| `continuous_backward_rates.py` | Calculates PDF-dependent backward branching rates and samples momentum sharing. |
| `isr.py` | Implements backward initial-state evolution. |
| `ordering_isr.py` | Supplies the ISR history representation used for reconstruction. |
| `fsr.py` | Implements helicity-resolved final-state evolution. |
| `ordering_fsr.py` | Generates ordered FSR histories used by the recoil comparison. |
| `shower_kinematics.py` | Reconstructs reference parton four-momenta from shower branchings. |
| `recoil_maps.py` | Implements recoil reconstruction and momentum-conservation checks. |
| `event_weights.py` | Calculates spin-dependent event weights. |
| `jet_clustering.py` | Clusters final-state partons into anti-kT jets. |
| `jet_observables.py` | Defines the inclusive-jet and dijet measurements. |
| `run_recoil.py` | Generates paired reference and global-recoil events and saves production blocks. |
| `analyze_results.py` | Combines blocks, calculates correlated uncertainties and produces plots. |
| `requirements.txt` | Lists required Python packages. |
| `data/boundary_bdssv24_nnpdf40mc_q0.npz` | Low-scale PDF boundary input. |
| `data/pdf_cache_nnpdf361.npz` | Evolved PDF table used for event generation. |
| `data/production/` | Production blocks, configuration and worker-group records. |
| `data/production/analysis/summary.json` | Numerical results, uncertainties and analysis diagnostics. |
| `data/production/analysis/block_estimates.npz` | Block estimates used for covariance calculations. |
| `results/` | Final PDF and PNG figures. |

## Observables

Jets use anti-kT with radius 0.6. Inclusive jets satisfy |eta| < 1 and pT >= 8 GeV. Dijets use the two leading accepted jets with pT1 > 12 GeV and pT2 > 8 GeV. Their imbalance qT is the magnitude of the vector sum of their transverse momenta, the normalized distribution includes all accepted dijets in its normalization.
