"""Analyze complete standalone ordering blocks with paired jackknife errors."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_ordering import verify_blocks, PT_EDGES, QT_EDGES, VARIANTS


GEV2_TO_NB = 389379.3721
COLORS = ("#126E82", "#D16A32", "#6B6F24")
LABELS = ("Angular", r"$k_\perp$", "Virtuality inspired")


def jackknife(values, transform):
    """Transform the full mean and delete one whole paired block at a time."""
    n = len(values)
    center = transform(values.mean(axis=0))
    total = values.sum(axis=0)
    replicas = np.asarray([transform((total - value) / (n - 1)) for value in values])
    error = np.sqrt((n - 1) / n * np.sum(
        (replicas - replicas.mean(axis=0)) ** 2, axis=0
    ))
    return center, error


def stepped_band(axis, edges, central, error, color, alpha=.18):
    lower = central - error
    upper = central + error
    axis.fill_between(
        edges,
        np.r_[lower, lower[-1]],
        np.r_[upper, upper[-1]],
        step="post",
        color=color,
        alpha=alpha,
        linewidth=0,
    )


def ratio_limits(axis, central, error):
    finite = np.isfinite(central) & np.isfinite(error)
    if not np.any(finite):
        axis.set_ylim(.5, 1.5)
        return
    low = min(1., float(np.min((central - error)[finite])))
    high = max(1., float(np.max((central + error)[finite])))
    margin = .12 * max(high - low, .05)
    axis.set_ylim(low - margin, high + margin)


def plot_observable(output, name, edges, central, error, ratio, ratio_error,
                    events, lo=None, lo_error=None, axes=None):
    if axes is None:
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(.70*430.206/72.27, 3.15), sharex=True,
            gridspec_kw={"height_ratios": [3 if name == 'ALL' else 2.4, 1], 'hspace': .09},
        )
    else:
        top, bottom = axes
    for index, (label, color) in enumerate(zip(LABELS, COLORS)):
        top.stairs(
            central[index], edges, baseline=None, color=color,
            linewidth=1.25, label=label,
        )
        stepped_band(top, edges, central[index], error[index], color)
        if index:
            bottom.stairs(
                ratio[index], edges, baseline=None, color=color, linewidth=1.25,
            )
            stepped_band(bottom, edges, ratio[index], ratio_error[index], color)

    if lo is not None:
        top.stairs(
            lo, edges, baseline=None, color=".35", linestyle="--",
            linewidth=1.25, label="Born",
        )
        # Match the manuscript: Born central curve only; errors stay in data.

    if name in ("denominator", "numerator"):
        top.set_yscale("log")
    else:
        top.axhline(0, color="black", linewidth=.6)
    bottom.axhline(1, color=".4", linestyle=':', linewidth=.7)
    ratio_limits(bottom, ratio[1:], ratio_error[1:])

    top.set_ylabel({
        "denominator": r"$d\sigma/dp_T$ [nb/GeV]",
        "numerator": r"$d\Delta\sigma/dp_T$ [nb/GeV]",
        "ALL": r"$A_{LL}$",
        "dijet_qt": r"$(1/\sigma_{jj})\,d\sigma_{jj}/dq_T$ [GeV$^{-1}$]",
    }[name])
    bottom.set_ylabel("Ratio")
    bottom.set_xlabel(r"Dijet $q_T$ [GeV]" if name == "dijet_qt" else r"Jet $p_T$ [GeV]")
    top.legend(frameon=False, fontsize=9, loc='upper left' if name == 'ALL' else 'upper right')
    for axis in (top, bottom):
        axis.grid(axis='y', alpha=.15, linewidth=.45)
        axis.tick_params(which='both', direction='in', top=True, right=True)
    if name == "dijet_qt":
        bottom.set_xlim(0, 8)
    else:
        bottom.set_xlim(8,45)
        bottom.set_xticks([10,20,30,40])
        if name == 'ALL':
            top.set_ylim(0,.045)
            top.set_yticks([0,.01,.02,.03,.04])
            bottom.set_yticks([.9,1.,1.1])
            bottom.set_ylim(.85,1.15)
        else:
            bottom.set_yticks([.8,.9,1])
            bottom.set_ylim(.72,1.04)
    if axes is not None:
        return
    fig.subplots_adjust(left=.17, right=.98, bottom=.145, top=.985)
    save_figure(fig, output, name)


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    if matplotlib.get_backend().lower() == 'pgf':
        subprocess.run(['pdftoppm', '-singlefile', '-png', '-r', '200',
                        str(output/f'{name}.pdf'), str(output/name)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    else:
        fig.savefig(output / f"{name}.png", dpi=200)
    plt.close(fig)


def plot_combined_spectra(output, saved):
    """Polarized and unpolarized spectra with paired ordering ratios."""
    fig, axes = plt.subplots(
        2, 2, figsize=(430.206/72.27, 3.6), sharex='col',
        gridspec_kw={'height_ratios': [2.4, 1], 'hspace': .09, 'wspace': .38},
    )
    for column, name in enumerate(('numerator', 'denominator')):
        plot_observable(
            output, name, PT_EDGES, saved[name], saved[name+'_se'],
            saved[name+'_ratio'], saved[name+'_ratio_se'], None,
            saved[name+'_LO'], saved[name+'_LO_se'], axes=axes[:, column],
        )
    axes[0, 1].get_legend().remove()
    fig.subplots_adjust(left=.10, right=.985, bottom=.13, top=.985)
    save_figure(fig, output, 'jet_spectra')


def plot_dijet_spectra(output, edges, central, error):
    """Absolute unpolarized/polarized dijet spectra and their paired ratio."""
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.6))
    labels = ("Angular", r"$k_\perp$ ordering", "Virtuality insp.")
    ylabels = (r"$d\sigma/dq_T$ [nb/GeV]",
               r"$d\Delta\sigma/dq_T$ [nb/GeV]", r"$A_{LL}$")
    for panel, axis in enumerate(axes):
        for variant, (label, color) in enumerate(zip(labels, COLORS)):
            stepped_band(axis, edges, central[panel, variant],
                         error[panel, variant], color)
            axis.stairs(central[panel, variant], edges, baseline=None,
                        color=color, linewidth=1.3, label=label)
        axis.set(xlim=(0, 8), xlabel=r"$q_T$ [GeV]", ylabel=ylabels[panel])
        axis.set_xticks([0, 2, 4, 6, 8])
        axis.tick_params(direction="in", top=True, right=True)
        axis.grid(axis="y", alpha=.15, linewidth=.5)
    # Match the manuscript comparison, including its linear axes.
    axes[0].set_ylim(0, 280)
    axes[1].set_ylim(0, 2.2)
    axes[1].set_yticks([0, .5, 1, 1.5, 2])
    axes[2].set_ylim(0, .0165)
    axes[2].set_yticks([0, .005, .010, .015])
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.subplots_adjust(left=.075, right=.985, bottom=.18, top=.98, wspace=.57)
    save_figure(fig, output, "dijet_qt_three_panel")


def dijet_spectra(values):
    """Input: normalized block mean [unpolarized/polarized, variant, bin]."""
    return np.stack((values[0] * GEV2_TO_NB / np.diff(QT_EDGES),
                     values[1] * GEV2_TO_NB / np.diff(QT_EDGES),
                     values[1] / values[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tex", action="store_true", help="Render with pdfLaTeX Latin Modern fonts")
    args = parser.parse_args()
    if args.tex:
        for program in ('pdflatex', 'pdftoppm'):
            if shutil.which(program) is None:
                raise RuntimeError(f'--tex requires {program} on PATH')
        plt.switch_backend('pgf')
        plt.rcParams.update({'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
                             'pgf.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}'})
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                         'font.size': 10, 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'legend.handlelength': 1.8, 'legend.labelspacing': .25,
                         'axes.linewidth': .7, 'pdf.fonttype': 42})

    configuration = json.loads((args.directory / "configuration.json").read_text())
    verify_blocks(args.directory, configuration, list(range(configuration["blocks"])))
    records = []
    fields = (
        "ps_u", "ps_d", "dense_lo_u", "dense_lo_d",
        "qt_u", "qt_d", "dijet_u", "normalization",
    )
    for block in range(configuration["blocks"]):
        with np.load(args.directory / f"block_{block:05d}.npz") as data:
            records.append({field: data[field].copy() for field in fields})

    args.output.mkdir(parents=True, exist_ok=False)
    shower = np.asarray([[record["ps_u"], record["ps_d"]] for record in records])
    born = np.asarray([
        [record["dense_lo_u"], record["dense_lo_d"]] for record in records
    ])
    dijet = np.asarray([
        np.concatenate((record["qt_u"], record["dijet_u"][:, None]), axis=1)
        * record["normalization"]
        for record in records
    ])
    # normalization already includes the per-block event-count denominator.
    # Keep u and d in the same block for a correlated A_LL uncertainty.
    dijet_absolute = np.asarray([
        np.stack((record["qt_u"], record["qt_d"])) * record["normalization"]
        for record in records
    ])
    jobs = (
        ("denominator", shower, born,
         lambda value: value[0] * GEV2_TO_NB / np.diff(PT_EDGES), PT_EDGES),
        ("numerator", shower, born,
         lambda value: value[1] * GEV2_TO_NB / np.diff(PT_EDGES), PT_EDGES),
        ("ALL", shower, born, lambda value: value[1] / value[0], PT_EDGES),
        ("dijet_qt", dijet, None,
         lambda value: value[:, :-1] / value[:, -1, None] / np.diff(QT_EDGES),
         QT_EDGES),
    )

    saved = {}
    events = configuration["blocks"] * configuration["events_per_block"]
    for name, values, born_values, transform, edges in jobs:
        with np.errstate(divide="ignore", invalid="ignore"):
            central, error = jackknife(values, transform)
            ratio, ratio_error = jackknife(
                values, lambda value: transform(value) / transform(value)[0]
            )
            if born_values is None:
                lo = lo_error = None
            else:
                lo, lo_error = jackknife(born_values, transform)

        saved.update({
            name: central,
            name + "_se": error,
            name + "_ratio": ratio,
            name + "_ratio_se": ratio_error,
        })
        if lo is not None:
            saved[name + "_LO"] = lo
            saved[name + "_LO_se"] = lo_error
        plot_observable(
            args.output, name, edges, central, error, ratio, ratio_error,
            events, lo, lo_error,
        )

    plot_combined_spectra(args.output, saved)
    with np.errstate(divide="ignore", invalid="ignore"):
        dijet_central, dijet_error = jackknife(dijet_absolute, dijet_spectra)
    for panel, name in enumerate(("dijet_qt_unpolarized", "dijet_qt_polarized",
                                  "dijet_qt_ALL")):
        saved[name] = dijet_central[panel]
        saved[name + "_se"] = dijet_error[panel]
    saved["qt_edges"] = QT_EDGES
    plot_dijet_spectra(args.output, QT_EDGES, dijet_central, dijet_error)
    np.savez_compressed(args.output / "dijet_qt_three_panel.npz",
                        edges=QT_EDGES, central=dijet_central, se=dijet_error)
    np.savez_compressed(args.output / "spectra.npz", **saved)
    report = {
        "blocks": configuration["blocks"],
        "events": events,
        "variants": list(VARIANTS),
        "uncertainty": "paired delete-one-complete-block jackknife",
        "Born_curve": "mean dense LO estimator stored in every production block",
        "configuration_hash": configuration["config_hash"],
        "dijet_three_panel": "absolute u and d spectra in nb/GeV; A_LL=d/u; paired block jackknife bands",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved restyled plots, spectra, Born curves, and report.")


if __name__ == "__main__":
    main()
