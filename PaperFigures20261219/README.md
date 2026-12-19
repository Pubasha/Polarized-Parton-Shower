# Final paper figures and reproducible analysis

This folder accompanies *Helicity-resolved parton shower for longitudinally polarized scattering processes*. Figure numbers refer to the December 19, 2026 manuscript. It adds the final plotting scripts and the signed dijet-imbalance analysis without changing existing production folders.

## Start here, Pubasha

The final numerical figures are in `figures/`. The editable diagrams for Figures 2, 4 and 7 are in `tikz/`. No new shower events were generated for this release. Figures 12 and 14 add the polarized spectrum and asymmetry to an analysis of already archived ordering and recoil events. The samples are independent and are not combined.

To reproduce the exact final numerical artwork, install NumPy, pypdf and pdfplumber in your usual Python environment and run from this folder:

```text
python3 figure_reproduction/standardize_grids.py --output-dir reproduced_figures
```

This uses the frozen vector plots and replaces only their grids. It checks that every non-grid numerical path, band, point, error bar and label remains identical. All panels use faint horizontal guides. Only Figure 1 retains vertical guides marking the horizontal log/linear transition. Physical zero and unity reference lines are retained.

This command is a faithful presentation replay, not a replacement for the underlying numerical calculation. For regeneration from arrays or for new statistics, use the per-figure instructions below and the existing generation folders.

## Figure map

| Figure | Content | Reproduction and existing calculation |
| --- | --- | --- |
| 1 | FSR inclusive validation | `figure1_reproduction/replot_figure3.py`, historical filename. The saved arrays are unchanged. Generation and helicity analysis are in `../Helicity_resolved_FSR/`. |
| 2, 4, 7 | Shower diagrams | Editable TikZ files in `tikz/`. |
| 3 | Multiplicity | `figure_reproduction/plot_multiplicity.py`. Saved inputs match `../Helicity_resolved_FSR/results/multiplicity/`. |
| 5 | PDF boundary ratios | Accepted collaborator vector artwork and final grid transform. Exact original two-panel plotting source has not been identified. See the qualification below. |
| 6 | Fine-binned ISR validation | `figure_reproduction/retype_isr_figure.py` preserves the accepted numerical artwork and replaces text with LaTeX labels. Exact 50-bin arrays and the original reference solver have not been identified. |
| 8 | STAR inclusive-jet asymmetry | Accepted vector artwork from `../HelicityResolved_FullShower/results/asymmetry.pdf`, followed by the grid transform. Production and analysis code and inputs are in that calculation folder. |
| 9 | Central polarized and unpolarized spectra | `figure_reproduction/combine_central_spectra.py` joins the original central panels without changing their contents. |
| 10 | STAR dijet invariant-mass asymmetry | `dijet_connector_repair/repair_figure12.py`, then `figure_reproduction/match_dijet_palette.py` and the grid transform. Saved numerical summary and STAR data are bundled. Existing generation code is in `../Helicity Resolved PP_Dijet/`. |
| 11, 13 | Inclusive ordering and recoil comparisons | `figure_reproduction/plot_inclusive_comparisons.py` reads the unchanged saved summaries. Existing production code and archives are in `../Ordering/` and `../Global Recoil/`. |
| 12, 14 | Dijet imbalance, unpolarized, polarized and asymmetry | `qt_study/extract_qt.py`, `analyze_qt.py` and `plot_qt.py`. See `qt_study/README.md` for extraction, pairing, units and statistical diagnostics. |

Plotters based on arrays require NumPy, Matplotlib and a LaTeX installation with Latin Modern. PDF retyping additionally requires pypdf, pdfplumber and Poppler. The panel-combination check uses Pillow. No NERSC allocation is needed to recreate the frozen figures. Individual plotting scripts produce the pre-grid artwork. The grid script reads only the filenames in `figure_reproduction/grid_inputs/manifest.json`. To style a regenerated plot, work on a copy of this release and replace the corresponding input PDF there before running the grid script. Figure 9 can be written to a chosen location with `python3 figure_reproduction/combine_central_spectra.py --output recreated_central.pdf`.

For Figure 10, the original array-based paper renderer is also available in the older shared repository at [HelicityResolvedPPDijetPrecisionTutorial20261024/figure11](https://github.com/Pubasha/Parton-Shower/tree/main/HelicityResolvedPPDijetPrecisionTutorial20261024/figure11). The preserved final vector artwork is checked against the same numerical summary.

## What changed numerically in the recent revisions

There were no fresh Monte Carlo runs. The saved ordering sample contains 20,992 independent hard pools and the recoil sample contains 65,536. Each pool has 128 events. The new extraction recovers signed polarized bin sums from the archived event weights and helicity scores. It adds absolute cross sections and asymmetries with 4,000 paired bootstrap replicas. All tails and rare migrations are retained. The final presentation changes leave all estimates and errors unchanged.

The compact block files are bundled, so the bootstrap can be rerun without loading the full event archives. The original archives, production configurations and PDF caches already exist in the parent repository. The release does not claim a new perturbatively accurate calculation of the small-imbalance observable.

## Sampling algorithms and historical inputs

The paper presents the inclusive weighted shower with rate S_a and weights only at branchings. The archived weighted points in Figure 1 instead used the equivalent positive-proposal rate A_a with a compensating survival weight between branchings. The inclusive expectations agree. Their finite-sample fluctuations need not agree, and the displayed errors belong to the archived sample. No event weights or errors have been relabeled as coming from a new S_a run. The weighted implementation is in `../Weighted_FSR/`. The original generator is also archived in the older shared repository at `Full Polarized/MC Shower/shower.py`.

The multiplicity calculation has a corresponding historical rate choice, documented in `implementation_notes/multiplicity_sampling.md`. It used one million events per initial species and method. The invariant-mass dijet calculation uses targeted Born-momentum and rapidity sampling, 16 azimuthal orientations and 4,000 paired bootstrap replicas of independent hard-event pools. The saved bands retain correlations between the Born and showered measurements. These implementation details are recorded here to keep the manuscript discussion concise.

## Remaining collaborator provenance items

The accepted Figures 5 and 6 can be reproduced exactly as vector artwork, including the final typography and grids. Their exact original array-to-figure producers have not been located. Figure 6 is the accepted finer, 50-bin version supplied by Pubasha. The earlier 17-bin figure must not be substituted for it. Its saved points and errors are unchanged. The manuscript and legend now say "DGLAP reference" without asserting an unverified Mellin implementation. Please add the fine-bin arrays, original plotting script, reference solver and normalization settings when available. The original two-panel Figure 5 plotting script should also be added.

All recoil generation modules match their frozen production hashes. Fifteen of seventeen ordering source files were recovered byte for byte. The original ordering driver and original postproduction analyzer were not recovered, although a cleaned driver is published. `source_inventory.json` distinguishes exact matches from these limitations. The new analysis is reproducible directly from the archived event data and does not depend on reconstructing that old driver.

The historical inclusive FSR cutoff test predates this update. The observed maximum asymmetry shift was about 0.00054 with Monte Carlo error about 0.00032, not a uniform bound. No new cutoff test was run. Its earlier summary is available in the older shared repository under `HelicityResolvedPPHighStatisticsTutorial20261003/validation/`.

## Verification

`MANIFEST.sha256.json` lists every file in this release. `figures/grid_verification.json` records the presentation-only checks. `source_inventory.json` records the hash-matched existing source locations and numerical inputs. The analysis JSON files retain bootstrap, jackknife, independent split and rare-block diagnostics. The two independent adversarial reviews did not identify a blocking error in the equations or shower definitions. They led to a more cautious Figure 6 agreement sentence and to the provenance distinctions above.
