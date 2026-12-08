"""Figure style shared by all experiments."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "savefig.dpi": 200,
})

STYLE = {
    "boosting": {"color": "#37358c", "linestyle": "-", "linewidth": 2.2, "marker": "o"},
    "boosting median": {"color": "#269bd5", "linestyle": "--", "linewidth": 1.5, "marker": "v"},
    "ridge": {"color": "#1b9e77", "linestyle": "-.", "linewidth": 1.5, "marker": "s"},
    "weekly": {"color": "#e68613", "linestyle": ":", "linewidth": 1.5, "marker": "^"},
    "persistence": {"color": "#cb444a", "linestyle": "--", "linewidth": 1.5, "marker": "D"},
    "average": {"color": "#a44c99", "linestyle": "-.", "linewidth": 1.5, "marker": "P"},
}


def grid(ax) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.3)
    ax.set_axisbelow(True)


def aggregation_figure(sizes: np.ndarray, curves: dict[str, np.ndarray], direct: dict[str, float],
                       path: Path) -> None:
    """Median over random subsets of the bottom-up nMAE (in %) against the number of households.

    ``curves[name]`` has shape ``(len(sizes), 3)``: the 10%, 50% and 90%
    quantiles over subsets; the band is drawn for the first curve only.
    ``direct`` holds the nMAE of models fitted to the aggregate of all households.
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    for i, (name, q) in enumerate(curves.items()):
        style = STYLE[name]
        if i == 0:
            ax.fill_between(sizes, 100 * q[:, 0], 100 * q[:, 2], color=style["color"], alpha=0.15, linewidth=0,
                            label=f"{name}, 10-90% of subsets")
        ax.plot(sizes, 100 * q[:, 1], markersize=4, label=f"{name}, bottom-up", **style)
    for name, value in direct.items():
        ax.plot([sizes[-1]], [100 * value], linestyle="none", marker="*", markersize=12,
                markeredgecolor="black", markeredgewidth=0.6, color=STYLE[name]["color"],
                label=f"{name}, fitted to the aggregate")
    ax.set(xscale="log", yscale="log", xlabel="Number of aggregated households",
           ylabel="Normalised MAE (%)", title="Day-ahead error of the summed load, test period Nov-Dec 2022")
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_yticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
    ax.minorticks_off()
    grid(ax)
    ax.legend(loc="lower left", frameon=False, ncol=1)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def quantile_week_figure(hours: np.ndarray, actual: np.ndarray, quantiles: np.ndarray, point: np.ndarray,
                         day_labels: list[str], title: str, path: Path) -> None:
    """Measured load, the point forecast and the 10-90% quantile band over consecutive hours."""
    fig, ax = plt.subplots(figsize=(8.0, 3.4), layout="constrained")
    ax.fill_between(hours, quantiles[:, 0], quantiles[:, 2], step="mid", color=STYLE["boosting"]["color"],
                    alpha=0.2, linewidth=0, label="10-90% quantile band (boosting)")
    ax.plot(hours, quantiles[:, 1], drawstyle="steps-mid", color=STYLE["boosting median"]["color"],
            linewidth=1.2, label="median (boosting)")
    ax.plot(hours, point, drawstyle="steps-mid", color=STYLE["ridge"]["color"], linewidth=1.2,
            linestyle="--", label="point forecast (ridge)")
    ax.plot(hours, actual, drawstyle="steps-mid", color="black", linewidth=1.0, label="measured")
    ax.set_xticks(hours[::24], day_labels)
    ax.set_xlim(hours[0] - 0.5, hours[-1] + 0.5)
    ax.set_ylim(0, 1.2 * max(actual.max(), quantiles.max()))
    ax.set(ylabel="kWh per hour", title=title)
    grid(ax)
    ax.legend(loc="upper left", frameon=False, ncol=4)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
