# Helicity-resolved proton–proton shower

This folder has the event-generation, jet-clustering and analysis codes for the complete helicity-resolved shower. The results/ folder contains three inclusive-jet plots: the double-spin asymmetry (asymmetry.pdf), polarized spectrum (polarized.pdf) and unpolarized spectrum (unpolarized.pdf).

The data/ folder contains the PDF inputs, STAR measurements and the 6,144 production shards used to generate these plots. 

## Installation
```sh
python3 -m pip install -r requirements.txt
```

## Reproduce the high-statistics plots
Combine the saved production shards and regenerate all three plots:

```sh
python3 analyze_results.py \
  --input data/production \
  --expected-shards 6144 \
  --output results/reproduced --tex
```

## Generate events and plot the results

`data/pdf_cache_production.npz` contains the evolved helicity PDF table used
for hard-event sampling and initial-state radiation. It was built with
`--nx 721 --nz 512 --nt 513`.

Generate events using the included table, then analyze the output:

```sh
python3 run_production_v2.py \
  --pdf-cache data/pdf_cache_production.npz \
  --output results/new_production \
  --shards 6144 --events-per-shard 1024 \
  --candidates-per-shard 20480 --seed-base 12345678900 \
  --isr-nz 96 --azimuth-samples 4

python3 analyze_results.py \
  --input results/new_production \
  --expected-shards 6144 --output results/new_analysis --tex
```

This generates 6,291,456 showered events. For a quick check, use the small test
below. 
To rebuild the PDF table from the included boundary input:

```sh
python3 pdf_table_cache.py --nx 721 --nz 512 --nt 513 \
  --output data/pdf_cache_rebuilt.npz
```

Use `--pdf-cache data/pdf_cache_rebuilt.npz` when generating events with that table.

## Generate a small test sample

```sh
python3 pdf_table_cache.py \
  --nx 61 --nz 64 --nt 81 \
  --output data/pdf_cache_test.npz

python3 run_production_v2.py \
  --pdf-cache data/pdf_cache_test.npz \
  --output results/test \
  --shards 4 \
  --events-per-shard 32 \
  --candidates-per-shard 1000 \
  --isr-nz 32

python3 analyze_results.py \
  --input results/test \
  --expected-shards 4 \
  --output results/test_plots
```

This tests the workflow, not production precision. The included production data contain 6,144 shards, 1,024 showered events per shard, 20,480 hard candidates per shard, a 721 × 512 × 513 PDF grid, and four azimuthal rotations to reduce the statistical fluctuations after jet clustering.

## Files

| File | Purpose |
|---|---|
| `kernels.py` | LO splitting kernels and helicity transition rules |
| `hard_amplitudes.py` | Helicity-dependent Born amplitudes |
| `hard_process.py` | Samples flavors, helicities and Born kinematics |
| `variable_pdf_evolution.py` | Builds the variable-flavor helicity PDF table |
| `continuous_backward_rates.py` | PDF-dependent backward rates and continuous $z$ sampling |
| `isr.py` | Backward initial-state shower |
| `fsr.py` | Helicity-resolved final-state shower |
| `shower_kinematics.py` | Reference angular momentum reconstruction |
| `event_generator.py` | Joins the hard process, ISR and FSR into an event |
| `jet_clustering.py` | E-scheme anti-$k_T$ clustering |
| `event_weights.py` | Correlated beam-helicity event estimators |
| `azimuth_average.py` | Optional correlated azimuthal averaging |
| `pdf_table_cache.py` | Builds, saves and loads evolved helicity PDF tables for event generation. |
| `run_production_v2.py` | Generates the shower and saves the jet-spectrum contributions needed to calculate cross sections, spin asymmetries and uncertainties. |
| `analyze_results.py` | Combines shards, calculates errors and makes plots |
| `requirements.txt` | Required Python packages. |
| `data/boundary_bdssv24_nnpdf40mc_q0.npz` | Prepared low-scale PDF boundary input. |
| `data/pdf_cache_production.npz` | Evolved PDF table used for event generation. |
| `data/star_*.csv` | STAR points and errors used in the asymmetry plot. |
| `results/*.pdf` | Three inclusive-jet plots from the included production data. |
| `data/production/` | The 6,144 cluster shards and metadata needed to reproduce the figures. |
| `data/spectra.npz` | Final numerical spectra, asymmetries, errors and covariance. |
| `data/report.json` | Analysis settings and provenance of those results. |

