"""Plot a saved dijet-asymmetry summary without regenerating events."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "results" / "dijet_summary.npz"
    )
    parser.add_argument(
        "--configuration", type=Path,
        default=ROOT / "results" / "configuration.json",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "figures"
    )
    args = parser.parse_args()

    configuration = json.loads(args.configuration.read_text())
    with np.load(args.summary, allow_pickle=False) as archive:
        result = {name: archive[name] for name in archive.files}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output.mkdir(parents=True, exist_ok=True)
    edges = np.asarray(result["mass_edges"], float)
    titles = ("East barrel + endcap", "West barrel + endcap", "Endcap + endcap")
    fig, axes = plt.subplots(
        2, 3, figsize=(10.5, 6.0), sharex="col",
        gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06},
    )
    for topology, title in enumerate(titles):
        upper, lower = axes[:, topology]
        displayed_bins = 7 if topology < 2 else 6
        shown_edges = edges[:displayed_bins + 1]
        plotted_low, plotted_high = [], []
        table = json.loads(
            (ROOT / "data" / f"hepdata_156055_v1_t{topology + 1}.json").read_text()
        )
        for row, point in enumerate(table["values"]):
            xlow, xhigh = (float(point["x"][0][key]) for key in ("low", "high"))
            value = float(point["y"][0]["value"])
            errors = {
                item["label"]: float(item["symerror"])
                for item in point["y"][0]["errors"]
            }
            error = np.hypot(errors["stat"], errors["sys"])
            plotted_low.append(value - error)
            plotted_high.append(value + error)
            upper.errorbar(
                0.5 * (xlow + xhigh), value,
                xerr=0.5 * (xhigh - xlow), yerr=error,
                fmt="s", ms=3.5, capsize=1.5, color="black",
                label="STAR 2015" if row == 0 else None,
            )
        for key, color, style, label in (
            ("lo_all", "C0", "--", "Born"),
            ("ps_all", "C1", "-", "Shower"),
        ):
            value = result[key][topology, :displayed_bins]
            error = result[key + "_standard_error"][topology, :displayed_bins]
            plotted_low.extend(value - error)
            plotted_high.extend(value + error)
            upper.stairs(value, shown_edges, color=color, ls=style, label=label)
            upper.fill_between(
                shown_edges, np.r_[value - error, (value - error)[-1]],
                np.r_[value + error, (value + error)[-1]],
                step="post", color=color, alpha=0.2,
            )
        ratio = result["ratio"][topology, :displayed_bins]
        ratio_error = result["ratio_standard_error"][topology, :displayed_bins]
        lower.stairs(ratio, shown_edges, color="C1")
        lower.fill_between(
            shown_edges, np.r_[ratio - ratio_error, (ratio - ratio_error)[-1]],
            np.r_[ratio + ratio_error, (ratio + ratio_error)[-1]],
            step="post", color="C1", alpha=0.2,
        )
        upper.axhline(0, color="0.4", ls="--", lw=0.8)
        lower.axhline(1, color="0.4", lw=0.8)
        span = max(plotted_high) - min(plotted_low)
        upper.set_ylim(
            min(min(plotted_low) - 0.08 * span, -0.003),
            max(plotted_high) + 0.24 * span,
        )
        lower.set_ylim(0.86, 1.26)
        lower.set_xlim(14, 70 if topology < 2 else 54)
        upper.set_title(title)
        lower.set_xlabel(r"$M_{jj}$ [GeV]")
        upper.grid(axis="y", alpha=0.2)
        lower.grid(axis="y", alpha=0.2)
        upper.legend(fontsize=8)
    axes[0, 0].set_ylabel(r"$A_{LL}$")
    axes[1, 0].set_ylabel(r"$A_{LL}^{\rm shower}/A_{LL}^{\rm Born}$")
    fig.suptitle(
        f"{configuration['blocks'] * configuration['events_per_block']:,} shower histories",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.11, top=0.91, wspace=0.25)
    fig.savefig(args.output / "dijet_asymmetry.png", dpi=200)
    fig.savefig(args.output / "dijet_asymmetry.pdf")
    plt.close(fig)
    print(f"Figures written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
