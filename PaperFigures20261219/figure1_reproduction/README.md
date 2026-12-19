# Consolidated Figure 1

This is the former Figure 3, retained as the single inclusive FSR validation figure. The former Figure 1 used the same weighted spectra, errors, bins, and Mellin DGLAP curves. The retained figure additionally shows the helicity-resolved result evaluated with analytically propagated helicity probabilities. The ordinate remains the helicity-difference density per unit energy fraction, `Delta D(z,t)`, without a leading factor of `z`.

The legend now reads "Helicity-resolved shower" rather than "Marginal shower". Each final parton contributes its conditional mean helicity, p+ minus p-, instead of a sampled helicity sign. Branching times, channels, flavors, and energy fractions remain stochastic. This is not an unpolarized helicity average or a third physical shower model.

## Reproduce the figure

Run `python3 replot_figure3.py` in this folder. This reads the bundled numerical cache and produces `fsr_helicity_polarized.pdf`, its PNG preview and `reproduction_audit.json`. It does not generate events, rebin, smooth, rescale or recalculate uncertainties.

Requirements are Python with NumPy and Matplotlib, pdfLaTeX with PGF and amsmath, and Poppler's `pdftoppm`. The script requires the original TeX rendering path and preserves the Computer Modern font family. The optional macOS TeX path is used only if it exists. Other installations can use their ordinary executable search path.

The source is `Helicity_resolved_FSR/plot_radii.py` from `git@github.com:Pubasha/Polarized-Parton-Shower.git`, commit `ee92f900f5e478d842d54a9b52fdd3cbe3551e48`. Its saved input is `Helicity_resolved_FSR/data/paper_radii/fsr_plot_inputs.npz`. The cache SHA-256 is checked before plotting. The original repository PDF is byte-identical to the manuscript's previous Figure 3.

All 12 conditional-mean spectra, 12 corresponding error arrays, 12 weighted spectra and their errors, analytic curves, bin edges and plot limits are unchanged. Colors, panel geometry, and line styles are preserved. Only the method legend changes and wraps to avoid overlapping the initial-parton label. The historical script name is retained for provenance.

## Verify against the original PDF

With NumPy and pypdf installed, run `python3 check_original_pdf.py`. It checks the original central curves against the cached means and compares all colored PDF graphics, including weighted point markers and error bars, with the regenerated PDF. The 1431 colored paths have identical drawing commands and colors. The maximum coordinate difference is below 0.006 PDF points, from PGF coordinate rounding. The ordinate labels and method legend are the only intended display changes.

The retained `original_figure3.pdf` is a verification reference, not the corrected manuscript figure. The original source code and data are not modified.
