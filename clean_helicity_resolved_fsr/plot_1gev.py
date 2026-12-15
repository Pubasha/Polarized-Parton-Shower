#!/usr/bin/env python3
"""Plot the explicit variable-flavor shower against piecewise Mellin DGLAP."""

from __future__ import annotations

import argparse
import subprocess
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "variable_nf_explicit"
DEFAULT_PROBABILISTIC_DATA = ROOT / "data" / "variable_nf_probabilistic"
DEFAULT_ANALYTIC = DEFAULT_DATA / "analytic"
ZMIN = 1.0e-3
ZSWITCH = 0.1


def batch_files(data_dir, estimator, initial, q, q0, helicity, zmin, events):
    prefix = "explicit_vfns" if estimator == "explicit" else "probabilistic_vfns"
    token = (
        f"{prefix}:initial{initial}:Q{q:.6f}:Q0{q0:.6f}:"
        f"h{helicity:+d}:zmin{zmin:.2e}:total{events}:"
    )
    files = sorted(path for path in (data_dir / "batches").glob("*.npz")
                   if token in path.name)
    if not files:
        raise FileNotFoundError(f"no explicit-helicity batches matching {token}")
    return files


def weighted_batch_mean_and_error(files, component, edge_name):
    samples = []
    event_counts = []
    edges = None
    for path in files:
        with np.load(path) as data:
            current_edges = np.asarray(data[f"edges_{edge_name}"])
            if edges is None:
                edges = current_edges
            elif not np.array_equal(edges, current_edges):
                raise ValueError("batch histogram edges do not match")
            nevents = int(data["nevents"])
            signed = (
                data[f"{component}_plus_{edge_name}"]
                - data[f"{component}_minus_{edge_name}"]
            )
            samples.append(signed / nevents / np.diff(edges))
            event_counts.append(nevents)

    samples = np.asarray(samples)
    event_counts = np.asarray(event_counts, dtype=float)
    fractions = event_counts / event_counts.sum()
    mean = np.average(samples, axis=0, weights=event_counts)
    if samples.shape[0] == 1:
        error = np.zeros_like(mean)
    else:
        correction = 1.0 - np.sum(fractions**2)
        variance = np.sum(
            fractions[:, None] * (samples - mean) ** 2, axis=0
        ) / correction
        error = np.sqrt(variance * np.sum(fractions**2))
    return mean, error, edges, int(event_counts.sum())


def bin_average(z, values, edges):
    result = []
    for low, high in zip(edges[:-1], edges[1:]):
        if high / low > 1.05:
            sample = np.geomspace(low, high, 241)
        else:
            sample = np.linspace(low, high, 241)
        result.append(
            np.trapezoid(np.interp(sample, z, values), sample) / (high - low)
        )
    return np.asarray(result)


def mixed_forward(z, log_fraction=0.40):
    z = np.asarray(z, dtype=float)
    safe = np.maximum(z, ZMIN * 1.0e-12)
    low = log_fraction * np.log(safe / ZMIN) / np.log(ZSWITCH / ZMIN)
    high = log_fraction + (1.0 - log_fraction) * (
        z - ZSWITCH
    ) / (1.0 - ZSWITCH)
    return np.where(z <= ZSWITCH, low, high)


def mixed_inverse(value, log_fraction=0.40):
    value = np.asarray(value, dtype=float)
    low = ZMIN * np.exp(value * np.log(ZSWITCH / ZMIN) / log_fraction)
    high = ZSWITCH + (value - log_fraction) * (
        1.0 - ZSWITCH
    ) / (1.0 - log_fraction)
    return np.where(value <= log_fraction, low, high)


def style_axis(ax, mode, row):
    if mode == "mixed":
        ax.set_xscale("function", functions=(mixed_forward, mixed_inverse))
        ax.set_xlim(ZMIN, 1.0)
        ticks = (1.0e-3, 1.0e-2, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
        labels = (
            r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$0.2$",
            r"$0.4$", r"$0.6$", r"$0.8$", r"$1.0$",
        )
        ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ticker.FixedFormatter(labels))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.axvline(ZSWITCH, color="#777777", lw=0.8, ls=":", alpha=0.65)
    elif mode == "small":
        ax.set_xscale("log")
        ax.set_xlim(1.0e-3, 0.2)
    else:
        ax.set_xlim(0.0, 1.0)
    ax.set_yscale("symlog", linthresh=0.02, linscale=0.8)
    ax.axhline(0.0, color="#333333", lw=0.8, zorder=0)
    ax.grid(alpha=0.22)
    ax.tick_params(direction="in", top=True, right=True)
    if row == 1:
        ax.set_xlabel(r"$z$")


def draw(
    data_dir, analytic, q, q0, helicity, zmin, events, output_dir, mode,
    estimator,
):
    edge_name = mode
    panels = (
        (0, 0, "u", "sigma", r"Initial $u$: $\Delta D_\Sigma$"),
        (0, 1, "g", "sigma", r"Initial $g$: $\Delta D_\Sigma$"),
        (1, 0, "u", "gluon", r"Initial $u$: $\Delta D_g$"),
        (1, 1, "g", "gluon", r"Initial $g$: $\Delta D_g$"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), sharex=True)
    total_events = {}
    for row, col, initial, component, title in panels:
        files = batch_files(
            data_dir, estimator, initial, q, q0, helicity, zmin, events
        )
        mean, error, edges, nevents = weighted_batch_mean_and_error(
            files, component, edge_name
        )
        if nevents != events:
            raise ValueError(f'Incomplete {initial} sample: found {nevents}, expected {events}')
        total_events[initial] = nevents
        centers = 0.5 * (edges[:-1] + edges[1:])
        if mode in ("mixed", "small"):
            logarithmic = (
                edges[1:] <= ZSWITCH
                if mode == "mixed"
                else np.ones_like(centers, dtype=bool)
            )
            centers[logarithmic] = np.sqrt(
                edges[:-1][logarithmic] * edges[1:][logarithmic]
            )

        z = analytic["z"]
        curve = helicity * analytic[f"{initial}_{component}"]
        target = bin_average(z, curve, edges)
        ax = axes[row, col]
        ax.stairs(mean, edges, color="#0072B2", lw=2.0, baseline=None)
        ax.fill_between(
            centers, mean - error, mean + error, step="mid",
            color="#0072B2", alpha=0.18, linewidth=0,
        )
        ax.stairs(target, edges, color="#D55E00", ls="--", lw=2.0,
                  baseline=None)
        ax.text(0.60, 0.94, rf"Initial ${initial}$", transform=ax.transAxes,
                ha="center", va="top",bbox=dict(facecolor='white',edgecolor='none'))
        ylabel = r"$\Delta D_\Sigma$" if component == "sigma" else r"$\Delta D_g$"
        ax.set_ylabel(ylabel)
        style_axis(ax, mode, row)

    estimator_label = (
        "Explicit helicity"
        if estimator == "explicit"
        else "Marginal shower"
    )
    handles = [
        plt.Line2D([], [], color="#0072B2", lw=2.4,
                   label=estimator_label),
        plt.Line2D([], [], color="#D55E00", lw=2.2, ls="--",
                   label="Mellin DGLAP"),
    ]
    axes[0, 0].legend(handles=handles, loc="lower right", frameon=True,
                      facecolor='white',edgecolor='none',framealpha=1,fontsize=13)
    axes[0, 1].text(0.96, 0.08,
        rf"$Q={q:g}\,\mathrm{{GeV}}\;\rightarrow\; Q_0={q0:g}\,\mathrm{{GeV}}$",
        transform=axes[0, 1].transAxes, ha="right", fontsize=11)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{estimator}_vfns_vs_mellin_Q{q:g}_Q0{q0:g}_h{helicity:+d}_"
        f"{events}-events_{mode}z"
    )
    fig.savefig(output_dir / f"{stem}.pdf",bbox_inches="tight",facecolor="white")
    if plt.rcParams['text.usetex']:
        subprocess.run(['pdftoppm','-singlefile','-png','-r','120',str(output_dir/f'{stem}.pdf'),str(output_dir/stem)],check=True)
    else:
        fig.savefig(output_dir / f'{stem}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                         'font.size': 13, 'pdf.fonttype': 42})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-tex', action='store_true', help='Use Matplotlib fonts without external LaTeX tools')
    parser.add_argument("--q", type=float, default=91.2)
    parser.add_argument("--q0", type=float, default=1.0)
    parser.add_argument("--initial-helicity", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--zmin", type=float, default=5.0e-5)
    parser.add_argument("--events", type=int, default=10_000_000,
                        help="events per initial state used by the batch driver")
    parser.add_argument(
        "--estimator", choices=("explicit", "probabilistic"), default="explicit"
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--analytic-dir", type=Path, default=DEFAULT_ANALYTIC)
    parser.add_argument("--output", type=Path)
    parser.add_argument('--mode',choices=('mixed','linear','small','all'),default='mixed')
    args = parser.parse_args()
    use_tex = not args.no_tex and bool(shutil.which('pdflatex') and shutil.which('pdftoppm'))
    if use_tex:
        plt.switch_backend('pgf')
        plt.rcParams.update({'text.usetex':True,'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
            'pgf.preamble':r'\usepackage{amsmath}'})
    else:
        print('Using Matplotlib fonts; paper fonts require pdflatex and pdftoppm on PATH.')

    data = args.data or (
        DEFAULT_DATA if args.estimator == "explicit" else DEFAULT_PROBABILISTIC_DATA
    )
    analytic_path = args.analytic_dir / (
        f"mellin_vfns:Q{args.q:.6f}:Q0{args.q0:.6f}.npz"
    )
    if not analytic_path.exists():
        raise FileNotFoundError(
            f"missing {analytic_path}; run build_variable_flavour_mellin.py first"
        )
    analytic = np.load(analytic_path)
    output = args.output or (ROOT / "results" / args.estimator)
    for mode in (("mixed", "linear", "small") if args.mode=='all' else (args.mode,)):
        draw(
            data, analytic, args.q, args.q0,
            args.initial_helicity, args.zmin, args.events, output, mode,
            args.estimator,
        )
    print(f"Saved comparison plots to {output}")


if __name__ == "__main__":
    main()
