#!/usr/bin/env python3
"""Plot frozen-heavy J_Sigma and J_g against piecewise Mellin evolution."""

from __future__ import annotations
import shutil
import argparse
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "analytic"))
from analytic_jetff import VARIABLE_FLAVOUR_JETFF


ROOT = Path(__file__).resolve().parent
ANALYTIC_DIR = ROOT / "analytic/engine"
DEFAULT_DATA = ROOT / "data/one_gev"
DEFAULT_PLOTS = ROOT / "results/one_gev"
ZMIN = 1.0e-3
ZSWITCH = 0.1


def analytic_curves(q, qr, cache_path):
    if cache_path.exists():
        return np.load(cache_path)

    import sys

    sys.path.insert(0, str(ANALYTIC_DIR))
    try:
        from mellin import MELLIN

        z = np.unique(
            np.concatenate(
                (np.geomspace(5.0e-5, ZSWITCH, 420),
                 np.linspace(ZSWITCH, 0.999, 580))
            )
        )
        mellin = MELLIN(npts=16, c=2.0, phi=3.0 * np.pi / 4.0, shift=0)
        jetff = VARIABLE_FLAVOUR_JETFF(mellin, nf=5)
        result = {"z": z}
        for initial in ("u", "g"):
            result[f"{initial}_sigma"] = np.asarray(
                [
                    jetff.get_J(x, qr**2, q**2, initial,
                                final_state="quarks")
                    for x in z
                ]
            )
            result[f"{initial}_gluon"] = np.asarray(
                [
                    jetff.get_J(x, qr**2, q**2, initial,
                                final_state="gluon")
                    for x in z
                ]
            )
    finally:
        sys.path.pop(0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, Q=q, QR=qr, **result)
    return np.load(cache_path)


def mixed_forward(z, log_fraction=0.40):
    z = np.asarray(z, dtype=float)
    safe = np.maximum(z, ZMIN * 1.0e-12)
    low = log_fraction * np.log(safe / ZMIN) / np.log(ZSWITCH / ZMIN)
    high = log_fraction + (1.0 - log_fraction) * (z - ZSWITCH) / (1.0 - ZSWITCH)
    return np.where(z <= ZSWITCH, low, high)


def mixed_inverse(value, log_fraction=0.40):
    value = np.asarray(value, dtype=float)
    low = ZMIN * np.exp(value * np.log(ZSWITCH / ZMIN) / log_fraction)
    high = ZSWITCH + (value - log_fraction) * (1.0 - ZSWITCH) / (1.0 - log_fraction)
    return np.where(value <= log_fraction, low, high)


def style_axis(ax, mode, component, bottom):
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
    else:
        ax.set_xlim(0.0, 1.0)
    if component == "sigma":
        ax.set_yscale("symlog", linthresh=0.02)
        ax.set_ylabel(r"$\Delta J_\Sigma^{\mathrm{all}}(z)$")
    else:
        ax.set_ylabel(r"$\Delta J_g(z)$")
    ax.axhline(0.0, color="#333333", lw=0.7, zorder=0)
    ax.grid(alpha=0.22)
    ax.tick_params(direction="in", top=True, right=True)
    if bottom:
        ax.set_xlabel(r"$z$")


def draw(q, qr, initial_data, analytic, output_dir, mode):
    plt.rcParams.update(
        {
            "text.usetex": True,
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r'\usepackage{amsmath}',
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 14,
            "axes.labelsize": 17,
            "axes.titlesize": 18,
            "legend.fontsize": 13,
            "pdf.fonttype": 42,
        }
    )
    panels = (
        (0, 0, "u", "sigma"),
        (0, 1, "g", "sigma"),
        (1, 0, "u", "gluon"),
        (1, 1, "g", "gluon"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), sharex=True)
    for row, col, initial, component in panels:
        ax = axes[row, col]
        data = initial_data[initial]
        key = "JSigma" if component == "sigma" else "Jg"
        ax.stairs(data[key], data["edges"], color="#0072B2", lw=2.1,
                  baseline=None)
        error = data[f"{key}_error"]
        ax.stairs(data[key] + error, data["edges"],
                  baseline=data[key] - error, fill=True,
                  color="#0072B2", alpha=0.18, linewidth=0)
        z = analytic["z"]
        curve = analytic[f"{initial}_{component}"]
        mask = (z >= data["edges"][0]) & (z <= data["edges"][-1])
        ax.plot(z[mask], curve[mask], color="#D55E00", ls="--", lw=2.0)
        ax.text(
        0.52, 0.85, rf"Initial ${initial}$",
        transform=ax.transAxes,
        ha="center", va="top", zorder=10,
        bbox=dict(facecolor="white", edgecolor="none", pad=2),
)
        style_axis(ax, mode, component, row == 1)

    handles = [
        plt.Line2D([], [], color="#0072B2", lw=2.5,
                   label="Weighted shower"),
        plt.Line2D([], [], color="#D55E00", lw=2.3, ls="--",
                   label="Mellin DGLAP"),
    ]
    legend = axes[0, 0].legend(
    handles=handles,
    loc="lower right",
    frameon=True,
    facecolor="white",
    edgecolor="none",
    framealpha=1,
    fontsize=14,)
    legend.set_zorder(20)
    axes[0, 1].text(0.96, 0.08,
        rf"$Q={q:g}\,\mathrm{{GeV}}\;\rightarrow\; Q_0={qr:g}\,\mathrm{{GeV}}$",
        transform=axes[0, 1].transAxes, ha="right", fontsize=11)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"weighted_variable_nf_frozen_heavy_qr{qr:g}_jet_functions_{mode}z"
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    converter = shutil.which("pdftoppm")
    if converter:
        subprocess.run(
            [converter, "-singlefile", "-png", "-r", "120",
            str(output_dir / f"{stem}.pdf"), str(output_dir / stem)],
            check=True,
        )
    else:
        print("PDF saved; PNG preview skipped because pdftoppm is unavailable.")
    plt.close(fig)


def main():
    plt.switch_backend('pgf')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=float, default=91.2)
    parser.add_argument("--qr", type=float, default=1.0)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_PLOTS)
    args = parser.parse_args()

    initial_data = {}
    for initial, parent in (("u", 1), ("g", 0)):
        filename = args.data / "jet" / (
            f"jet:modevariableflavourfrozenheavy:Q{args.q:.6f}:QR{args.qr:.6f}:pp{parent}.npy"
        )
        initial_data[initial] = np.load(filename, allow_pickle=True).item()
    cache = args.data / "analytic" / (
        f"mellin:frozenheavy:Q{args.q:.6f}:QR{args.qr:.6f}.npz"
    )
    curves = analytic_curves(args.q, args.qr, cache)
    for mode in ("mixed", "linear"):
        draw(args.q, args.qr, initial_data, curves, args.output, mode)
    print("Saved variable-flavour plots to", args.output)


if __name__ == "__main__":
    main()
