# Weighted final-state shower

Variable-flavour weighted FSR and its Mellin DGLAP comparison, with saved polarized inclusive distributions for initial u and g. Evolution to 1 GeV crosses the charm and bottom thresholds; heavy quarks stop branching below their thresholds and remain counted.

| File or folder | Purpose |
|---|---|
| `mc/shower.py` | Weighted inclusive shower and histogram accumulation. |
| `mc/params.py` | Coupling input, thresholds and splitting cutoff. |
| `mc/Gluonic_alphaS_MC.py` | Running coupling and evolution intervals. |
| `mc/main_jet_func.py` | Generate batches and combine their spectra. |
| `mc/tables/` | Inverse sampling tables for the splitting proposals. |
| `mc/build_tables.py` | Construct the inverse-CDF sampling tables for the splitting proposals. |
| `analytic/analytic_jetff.py` | Variable-flavour Mellin evolution. |
| `analytic/engine/` | Supporting kernels, coupling and Mellin inversion. |
| `plot_one_gev.py` | Compare saved 1 GeV spectra with Mellin DGLAP. |
| `plot_radii.py` | Plot the saved three-radius weighted distributions with paper typography. |
| `data/one_gev/` | Variable-flavour batches, combined spectra and analytic reference. |
| `data/radii/` | Historical five-flavour figure inputs and provenance. |
| `results/` | PDF figures and PNG previews. |

Run from this folder:

```sh
python3 -m pip install -r requirements.txt
python3 plot_one_gev.py
python3 plot_radii.py
```

Plotting uses pdfLaTeX with Latin Modern, PGF and amsmath, plus `pdftoppm` for previews. The radius figure has four panels at r_theta = 0.8, 0.6, 0.2. 

Generate a small independent test (not production precision):

```sh
python3 mc/main_jet_func.py --events 100 --batch-size 50 --output data/test
python3 plot_one_gev.py --data data/test --output results/test
```

