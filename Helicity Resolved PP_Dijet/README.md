# Dijet invariant-mass asymmetry

This folder contains the generation, analysis and plotting codes; `data/` contains the PDF inputs and STAR measurements.
`results/dijet_summary.npz` contains the final numerical results and uncertainties from 72,876,032 histories used for the published plot. 
Run the following commands from this folder.

Install dependencies once:
```sh
python3 -m pip install -r requirements.txt
```

Plot the saved published result:
```sh
python3 plot_results.py --output results/replotted
```

Generate and analyze a new small test sample:
```sh
python3 run_dijet.py --output results/example --blocks 4 --events-per-block 32 --seed 921128101 --prepare-only
python3 run_dijet.py --output results/example --blocks 4 --events-per-block 32 --seed 921128101 --workers 4
python3 analyze_results.py results/example --figure-output results/example/figures
```

The small sample tests the workflow; increase statistics for physics results. 
## What each file does

| File | Purpose |
| --- | --- |
| `run_dijet.py` | Generates hard events, runs both showers and records Born and showered dijet histograms. |
| `analyze_results.py` | Combines production blocks, calculates cross sections and asymmetries with correlated errors, and plots them. |
| `plot_results.py` | Draws the dijet asymmetry and shower/Born ratio from a saved numerical summary. |
| `dijet_observables.py` | Selects jet pairs, calculates their mass and topology, and supplies targeted hard sampling and azimuth averaging. |
| `hard_process.py` | Samples the hard-scattering kinematics, parton flavors and helicities. |
| `hard_amplitudes.py` | Calculates the helicity-dependent hard-scattering matrix elements. |
| `kernels.py` | Defines QCD splitting kernels, daughter-helicity probabilities and integrated branching rates. |
| `fsr.py` | Provides the basic final-state shower, splitting samplers and daughter-helicity sampling. |
| `ordering_fsr.py` | Uses those FSR helpers to generate and select branching candidates; production selects angular ordering. |
| `isr.py` | Provides backward ISR evolution and constructs ancestor and emitted-sister momenta. |
| `ordering_isr.py` | Adds ordering controls and proposal records to backward ISR; production uses its angular mode. |
| `backward_rates.py` | Supplies backward-rate tables and helper calculations using helicity-dependent PDFs. |
| `continuous_backward_rates.py` | Evaluates backward branching rates and samples continuous momentum fractions. |
| `event_weights.py` | Caches ISR rate calculations and sums over hidden helicities to calculate the event spin weight. |
| `shower_kinematics.py` | Supplies the momentum-reconstruction functions used by the showers. |
| `jet_clustering.py` | Clusters final-state partons into anti-kT jets by adding their four-momenta. |
| `pdf_evolution.py` | Supplies the basic helicity-resolved DGLAP evolution machinery. |
| `variable_pdf_evolution.py` | Evolves the PDF boundary input across charm and bottom thresholds and provides PDF interpolation. |
| `pdf_table_cache.py` | Builds, saves and loads the evolved PDF table. |
| `requirements.txt` | Lists the Python packages needed to run the code. |
| `.gitignore` | Excludes selected generated files and Python bytecode from Git. |

## Data and results

| File | Purpose |
| --- | --- |
| `data/boundary_bdssv24_nnpdf40mc_q0.npz` | Low-scale PDF input from which the shower PDF table is built. |
| `data/pdf_cache_nnpdf361.npz` | Evolved PDF table used during hard-event sampling and ISR. |
| `data/precision_proposal.json` | Fixed hard-event sampling preferences, compensated by inverse sampling weights. |
| `data/hepdata_156055_v1_t1.json` | STAR east-barrel–endcap measurements. |
| `data/hepdata_156055_v1_t2.json` | STAR west-barrel–endcap measurements. |
| `data/hepdata_156055_v1_t3.json` | STAR endcap–endcap measurements. |
| `data/hepdata_provenance.txt` | Records the source of the STAR data. |
| `results/dijet_summary.npz` | Final theory curves and uncertainties from the 72,876,032-history calculation. |
| `results/configuration.json` | Records the settings and source fingerprints of that published calculation. |
| `results/figures/dijet_asymmetry.pdf` and `.png` | Archived paper plot generated from the saved results. |
