# Dijet imbalance comparison

The paper uses two separate figures, each with three side-by-side panels: the unpolarized differential cross section, the signed polarized differential cross section, and the double-spin asymmetry. The ordering section compares the three ordering prescriptions. The following recoil section compares the reference reconstruction with exact global recoil, both using angular ordering. The two studies have independent angular reference samples that are never pooled. This update changes only presentation, not the numerical inputs or uncertainties.

## Recreate the figures

With NumPy, Matplotlib, pdfLaTeX, Latin Modern and Poppler available, run

```text
python3 plot_qt.py
```

The script reads `data/ordering_analysis.npz` and `data/recoil_analysis.npz`. These compact files contain the frozen central values, standard errors and quantiles, without the replica arrays. They are unchanged from the validated v14 analysis. The script does not regenerate events or rerun the statistical analysis. The final paper applies `../figure_reproduction/standardize_grids.py` as an additional presentation-only step. The final PDFs are supplied under `../figures/`.

`figures/dijet_qt_ordering.pdf` belongs in the ordering section. `figures/dijet_qt_recoil.pdf` belongs in the recoil section. Each has exactly three panels. `figures/dijet_qt_paired_ratios.pdf` remains a supplementary diagnostic outside the manuscript. Every diagnostic ratio uses the matching angular reference from its own sample, preserving covariance within that study.

## Reproduce the analysis

The release includes `data/ordering_blocks.npz` and `data/recoil_blocks.npz`. They contain complete independent hard-pool sums for every variant and helicity combination, all ten qT bins and the all-qT selected totals. Copy the data directory before repeating the statistical calculation because the analyzer writes new analysis files into its input directory:

```text
cp -R data analysis_check
python3 analyze_qt.py ordering --directory analysis_check
python3 analyze_qt.py recoil --directory analysis_check
```

Each command uses 4000 paired ordinary block-bootstrap replicas, with fixed independent seeds. Delete-one-block jackknife errors, two independent half splits, independent quarters, maximum single-block variance fractions and leave-one-out shifts are also saved. Blocks, not individual resampled hard events, are the independent units. Each replica jointly resamples all variants and both helicity combinations.

`extract_qt.py` rebuilds the compact block files from the original cleaned repository. It verifies the configuration digest, full block and disjoint group coverage, exact 64-bit hard seed coverage, PDF cache hash, source provenance, and event-level histogram reconstruction. It never runs a shower or changes a source archive. Use `python3 extract_qt.py --help` for arguments.

## Inputs and units

- Ordering: 20992 blocks of 128 events, totaling 2686976 events. Configuration `ab34cfa62a81c0daaeed8c6d615bd19418a8b21e3e0633da7f1548771bb27811`.
- Recoil: 65536 blocks of 128 events, totaling 8388608 events. Configuration `d0acb906486c51d0009662856bff0b61f1d526afb273c8530691691e6bde14db`.
- Both use three Born flavors, the same PDF boundary and evolution, 200 GeV collision energy, anti-kT radius 0.6, absolute jet pseudorapidity below 1, and leading and subleading jet cuts of 12 and 8 GeV.
- Ordering compares angular, transverse-momentum and virtuality-inspired FSR together with the specified ISR constraints, retaining reference momentum reconstruction.
- Recoil retains the original angular histories and weights. Only the momentum reconstruction changes. Alternative ordering with exact recoil is not calculated here.
- Each signed event contribution is its unpolarized event weight times the exact marginalized helicity score. The ordering archive needs its saved block normalization. The recoil archive already includes that normalization in `event_u`.
- Cross sections are converted from GeV^-2 to nb with factor 389379.3721 and divided by bin width. The asymmetry is the ratio of the integrated signed and unpolarized bin cross sections, not an average of per-event asymmetries.
- The displayed range is 0 to 8 GeV. All tails are retained in the block records and total normalizations. No smoothing, clipping of weights, sample trimming or effect-dependent stopping is used.
- The paper now plots absolute spectra. The previous unit-area unpolarized distributions are reproduced independently by dividing the bin sums by each full selected dijet rate and its bin width.

## Interpretation and checks

The low-qT ordering asymmetry changes less than its separate cross sections, but the cancellation is incomplete. In the first bin the transverse-momentum to angular asymmetry ratio is 0.86352 with paired MC standard error 0.03564. For virtuality-inspired ordering it is 1.05357 with standard error 0.02746. Exact recoil gives a ratio of 0.13685 with standard error 0.02776 to its paired angular reference.

The exact-recoil errors at larger qT receive substantial contributions from rare migrations across the jet cuts. The largest contributions to the asymmetry variance are about 31%, 85% and 57% in the 2 to 3, 3 to 5 and 5 to 8 GeV bins. Those events are retained. They pass the momentum-conservation checks. Agreement of the asymmetries from 3 to 8 GeV is an agreement within the measured Monte Carlo errors, not a high-precision cancellation claim. The individual spectra remain substantially different there.

Bootstrap and jackknife standard errors agree within 2.7% across the displayed bins. Independent contiguous and even-odd splits were checked without changing the sample. The two angular references agree within 1.6 independent MC standard errors binwise for the displayed observables. No new NERSC allocation or event generation was needed for this revision.

## Source provenance limitation

All recoil generation modules and its PDF input match their recorded production hashes. The ordering configuration and PDF input match. Several ordering files were reorganized when the cleaned repository was prepared, so not every file in `Ordering/` is byte-identical to the production manifest. A subsequent audit recovered 15 of the 17 exact original ordering files in `Helicity Resolved PP_Dijet/`, including `event_weights.py` and `ordering_isr.py`. See `../source_inventory.json`. The original bytes of `run_ordering.py` and the postproduction `analyze_results.py` were not recovered. The cleaned driver is published, but is not the byte-identical original driver. The original provenance JSON is preserved as a historical extraction record. Event-level reconstruction of both stored helicity combinations and the published unpolarized spectra provides a separate numerical check. Do not describe the ordering source bundle as fully byte-verified.
