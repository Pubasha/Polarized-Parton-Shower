# Figure 12 baseline-connector correction

This is the dijet invariant-mass asymmetry comparison in the December 15 draft, labeled `fig:dijet-star`. It was Figure 11 in the October manuscript.

## Reproduce the exact correction

Run `python3 repair_figure12.py` from this folder. Dependencies are NumPy and pypdf. This creates `dijet_asymmetry.pdf` and `reproduction_audit.json`.

For a PNG preview, run:

```sh
pdftoppm -singlefile -scale-to 1500 -png dijet_asymmetry.pdf dijet_asymmetry
```

## What is changed

The original stair curves connected their first and last bin values to a baseline. The right-hand connector looked like a physical drop at the end of the spectrum. The script removes only the two artificial connector segments from each of the nine curves. This is equivalent to plotting a Matplotlib staircase with `baseline=None`.

The correction works directly on the saved vector artwork. It is not a new plotting run from the arrays and does not run or reanalyze any shower events. This preserves the exact collaborator-specific typography, layout, colors, experimental points, uncertainty polygons, bin boundaries and physical step vertices. Dashed curves begin at the physical first-bin level rather than at a baseline connector.

`original_figure12.pdf` is the unmodified figure supplied with the manuscript. Its SHA-256 is `6ecffb6b546b8d8f7f23d2e1d1c3e3d6a177a25d85a4c1635a945626d1b6566d`. The script refuses an unexpected input hash or unexpected curve geometry.

## Numerical provenance and checks

`dijet_summary.npz` is copied unchanged from `Helicity Resolved PP_Dijet/results/dijet_summary.npz` in `Pubasha/Polarized-Parton-Shower` at commit `ee92f900f5e478d842d54a9b52fdd3cbe3551e48`. It is byte-identical to the archived October manuscript input. Its SHA-256 is `952272becd8a0d8dfcc668aca669c25e871e1ea912e4537892e7b41a17d02fdc`.

The three included HEPData JSON tables are also unchanged copies from that repository's dijet `data` folder.

The script verifies all nine central curves against the saved arrays using their linear coordinate maps. The largest discrepancy is below 0.0006 PDF points, consistent with the original PGF coordinate rounding. It then reopens the corrected PDF and checks that:

- Every physical bin vertex is exactly unchanged.
- All content operations outside the 18 deleted line commands and nine relocated path starts are exactly unchanged.
- Every uncertainty band, experimental point and experimental error bar is unchanged.
- Page dimensions and text are unchanged.
- The saved numerical input hash is unchanged.

The preview was visually checked after correction. No tails, bins, values or uncertainties were removed or rescaled.
