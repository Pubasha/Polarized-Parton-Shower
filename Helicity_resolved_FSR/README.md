# Helicity-resolved final-state shower

Standalone variable-flavour showers with explicit or marginalized helicities, inclusive comparisons with Mellin DGLAP, and weighted-versus-helicity-resolved multiplicities. Both methods cross charm and bottom thresholds on evolution from 91.2 to 1 GeV. Heavy quarks remain counted but stop branching below their thresholds.

## Contents

| File or folder | Purpose |
|---|---|
| `codes/fixed_helicity_shower.py` | Explicit and marginalized helicity evolution. |
| `codes/run_variable_flavour_explicit.py` | Generate batches with sampled helicities. |
| `codes/run_variable_flavour_probabilistic.py` | Generate batches with helicity probabilities. |
| `codes/variable_flavour_mellin.py`, `codes/build_variable_flavour_mellin.py` | Define and calculate the analytic reference. |
| `analytic/engine/` | Local analytic dependencies. |
| `plot_1gev.py` | Plot either inclusive 1 GeV sample. |
| `plot_radii.py` | Plot the four-panel historical radius comparison. |
| `multiplicity/run_variable_multiplicity.py` | Generate multiplicities for both formulations. |
| `multiplicity/weighted/` | Weighted comparison generator and coupling parameters. |
| `multiplicity/analyze_variable_multiplicity.py` | Calculate probabilities and errors and draw the comparison. |
| `data/` | Inclusive samples and analytic references. |
| `multiplicity/data/` | Multiplicity production batches. |
| `results/` | PDF figures and PNG previews. |

## Reproduce the figures

Run from this folder:

```sh
python3 -m pip install -r requirements.txt
python3 plot_1gev.py --estimator explicit
python3 plot_1gev.py --estimator probabilistic
python3 plot_radii.py
python3 multiplicity/analyze_variable_multiplicity.py multiplicity/data --output results/multiplicity_reproduced
```

Plotting requires pdfLaTeX with Latin Modern, PGF and amsmath, plus `pdftoppm`. Choose a new output directory for multiplicity analysis. The included 1 GeV figures use a mixed horizontal axis: logarithmic below z = 0.1 and linear above it.

The 1 GeV samples contain ten million events per species and method. Labels Initial u and g denote positive-helicity initiators. Multiplicity uses one million events per species and method, a fraction cut of 5e-5 and a linear vertical axis. The multiplicity comparison uses the physical helicity-summed target clock V_a and the mixed proposal with eta = 0.9, as in the draft. Event weights are products of branching factors (A_a^(N)/V_a) P_aℓ/G_aℓ^(N); the event survival correction is unity. 

## Generate small tests

```sh
python3 codes/run_variable_flavour_explicit.py --events 20 --batch-size 10 --workers 1 --output data/test_explicit
python3 codes/run_variable_flavour_probabilistic.py --events 20 --batch-size 10 --workers 1 --output data/test_marginal
python3 multiplicity/run_variable_multiplicity.py --events 20 --batch-size 10 --workers 1 --physical-mixture 0.9 --output multiplicity/test
```

These test operation, not statistical agreement. Rebuild the Mellin reference with `python3 codes/build_variable_flavour_mellin.py --output data/new_reference`. 

