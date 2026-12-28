"""Plot validation popularity, Movies & TV win rates, and the CF sweep for the SI."""
import argparse
import json
import math
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

import plot_cf_scaling_curve as scaling
from paper_tooling import plotting
from paper_tooling.results import load_aggregate_metric


DATASETS = dict(plotting.DATASETS.values())  # results folder -> label

# CF grid axes.
CF_FACTORS = [10, 25, 50, 100, 250, 500, 1000]
CF_ALPHAS = [0.4, 1.0, 4.0, 10.0, 40.0, 100.0, 400.0, 1000.0, 4000.0,
             10000.0, 40000.0]


def load_cf_grid(results: Path, dataset: str) -> np.ndarray:
    """Maximum validation NDCG@10 over regularization at each grid point, at the largest training size."""
    matrix = np.full((len(CF_FACTORS), len(CF_ALPHAS)), np.nan)
    runs = {path: json.loads(path.read_text())
            for path in (results / dataset / "validation").rglob("*collaborative_filtering*eval_stats.json")
            if "all-selected-models" not in str(path.relative_to(results))}
    caps = {path: data["data_details"].get("n_train_interactions") for path, data in runs.items()
            if data["data_details"].get("n_train_users") is None}
    largest = max(cap for cap in caps.values() if cap is not None)
    for path in (path for path, cap in caps.items() if cap == largest):
        data = runs[path]
        model = data["classifier_details"]["model_kwargs"]
        i = CF_FACTORS.index(model["factors"])
        j = CF_ALPHAS.index(float(model["alpha"]))
        value = load_aggregate_metric(path, data, "user_wise_ndcg_at_10", write_cache=False)
        if value is None:
            raise ValueError(f"Missing NDCG@10 for {path}")
        matrix[i, j] = np.fmax(matrix[i, j], value)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Incomplete validation grid at {largest} interactions for {dataset}")
    return matrix


def _draw_heatmap(ax, matrix: np.ndarray, xticklabels: list[str], yticklabels: list[str]):
    """Heatmap with values ascending bottom to top, each cell annotated (".482"), the best one bold in a crimson box."""
    norm = mcolors.Normalize(vmin=matrix.min(), vmax=matrix.max())
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", norm=norm, origin="lower")
    ax.grid(False)
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels(xticklabels, fontsize=9.0)
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels(yticklabels, fontsize=9.0)
    ax.tick_params(axis="both", which="both", length=0)
    best = np.unravel_index(np.argmax(matrix), matrix.shape)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, f"{v:.3f}"[1:], ha="center", va="center", color="black" if norm(v) >= 0.55 else "white",
                fontsize=8.0, fontweight="bold" if (i, j) == best else "normal")
    ax.add_patch(Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False, edgecolor="crimson", linewidth=2.2,
                           zorder=5))
    return im


def _save(fig, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = out_base.with_suffix(f".{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")


def plot_cf_figure(grids: dict[str, np.ndarray], out_base: Path) -> None:
    """2x3 grid of factors x alpha heatmaps, one per dataset, per-panel
    color normalization (NDCG ranges differ a lot across datasets)."""
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 7.2))
    for idx, (dataset, label) in enumerate(DATASETS.items()):
        ax = axes[idx // 3, idx % 3]
        im = _draw_heatmap(ax, grids[dataset], [_format_compact(a) for a in CF_ALPHAS],
                           [_format_compact(f) for f in CF_FACTORS])
        ax.set_title(label)
        if idx // 3 == 1:
            ax.set_xlabel(r"Confidence weight $\alpha$")
        if idx % 3 == 0:
            ax.set_ylabel("Factors")
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label("NDCG@10", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        cbar.outline.set_visible(False)
    fig.tight_layout()
    _save(fig, out_base)
    plt.close(fig)


# Per-panel y-limit padding (lo_factor, hi_factor) on the log popularity axis.
DEFAULT_YLIM_PAD = (0.8, 1.25)
# AZ Music and AZ Movies&TV span only ~1.3-1.4x within the plotted x-range;
# the default padding flattens their lines into the middle of the panel, so
# zoom in tighter (Movies&TV slightly less so).
YLIM_PAD_OVERRIDES = {
    "AZ Music": (0.93, 1.07),
    "AZ Movies&TV": (0.9, 1.1),
}


def _format_compact(v: float, _pos=None) -> str:
    return f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"


def _nice_log_yticks(lo: float, hi: float) -> list[float]:
    """Up to 4 round tick values inside [lo, hi] for a sub-decade log axis.

    The default LogFormatter labels minor ticks as wide ``n x 10^k`` mathtext
    when the range spans less than a decade, which collides with the
    neighboring panel; explicit round ticks with compact labels stay narrow."""
    mantissas = (1, 1.5, 2, 3, 4, 5, 6, 8)
    if hi / lo < 2:  # zoomed-in panel: finer grid so it still gets 3-4 ticks
        mantissas = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8)
    e_lo = math.floor(math.log10(lo))
    e_hi = math.ceil(math.log10(hi))
    cands = [m * 10 ** e for e in range(e_lo, e_hi + 1) for m in mantissas]
    cands = [v for v in cands if lo <= v <= hi]
    if len(cands) <= 4:
        return cands
    idx = np.linspace(0, len(cands) - 1, 4).round().astype(int)
    return sorted({cands[i] for i in idx})


def plot_combined_positive(path: Path, output_dir: Path):
    """Smooth mean popularity over a dense grid of validation profile lengths."""
    # The written digits exactly: pandas 3 reads them so by default and deprecates float_precision.
    exact = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    bins = pd.read_csv(path, **exact)

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(13, 2.9), dpi=300)
    # Leave room for each panel's log-axis tick labels.
    fig.subplots_adjust(bottom=0.28, top=0.87, left=0.065, right=0.99, wspace=0.42)

    for ax, (dataset, label) in zip(axes, DATASETS.items()):
        series = bins[bins.dataset == dataset].set_index("num_profile_interactions")["mean"]
        grid = pd.RangeIndex(series.index.min(), series.index.max() + 1)
        smoothed = series.reindex(grid).rolling(window=20, center=True, min_periods=1).mean()
        ax.plot(smoothed.index, smoothed, color=scaling.FAMILY_COLORS[dataset.split("_")[0]], linewidth=1.8)
        ax.set_yscale("log")
        ax.set_xticks([10, 20, 30, 40])
        # From the shortest eligible profile to the 98% quantile of the lengths, 20 to 40.
        # set_xlim AFTER set_xticks: setting ticks expands the view limits.
        x_hi = min(max(grid.to_series().quantile(0.98), 20), 40)
        ax.set_xlim(5, x_hi)
        shown, pad = smoothed[smoothed.index <= x_hi], YLIM_PAD_OVERRIDES.get(label, DEFAULT_YLIM_PAD)
        y_lo, y_hi = float(shown.min()) * pad[0], float(shown.max()) * pad[1]
        ax.set_ylim(y_lo, y_hi)
        ax.set_yticks(_nice_log_yticks(y_lo, y_hi))
        ax.yaxis.set_major_formatter(FuncFormatter(_format_compact))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_title(label, fontsize=11)
    axes[0].set_ylabel("Mean item popularity")

    fig.supxlabel("Number of profile interactions per validation user", fontsize=11, y=0.10)

    legend_handles = [Line2D([0], [0], color=scaling.FAMILY_COLORS[family.lower()], linewidth=1.8,
                             label=f"Popularity (mean, moving avg.) — {family}") for family in ("Amazon", "Goodreads")]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=2,
        bbox_to_anchor=(0.5, -0.05), frameon=True, framealpha=0.9, edgecolor="0.8",
    )

    _save(fig, output_dir / "item_popularity_mean_positive_combined_val_xmax-40")
    plt.close(fig)


def plot_movies_tv(path: Path, output_dir: Path):
    """Each win counts one point, each tie half a point."""
    df = pd.read_csv(path)
    curves: dict[str, dict] = {metric: {} for metric in scaling.WINRATE_METRICS}
    for (metric, model), rows in df.groupby(["metric", "model"], sort=False):
        rows = rows.sort_values("n_train_interactions")
        curves[metric][model] = (rows.n_train_interactions.to_numpy(dtype=float),
                                 (rows.twice_wins_plus_ties / (2 * rows.n_users)).to_numpy())
    scaling.plot_winrate_lines(
        curves, dict(zip(df.model.unique(), scaling.MULTI_MODEL_COLORS)), "test", "interactions",
        output_dir / "cf_winrate_grid_multi-llm_amazon-movies-tv_x-interactions_sel-ndcg-at-10")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = args.archive / "figure_inputs"
    if (inputs / "movies_tv_win_rates.csv").is_file():  # several LLMs: not in the results of `export_study.py`
        plot_movies_tv(inputs / "movies_tv_win_rates.csv", args.output)
    plt.rcdefaults()
    sns.set_theme(style="whitegrid")
    plot_combined_positive(inputs / "validation_popularity.csv", args.output)
    plt.rcParams["axes.titleweight"] = "bold"
    grids = {d: load_cf_grid(args.archive / "results", d) for d in DATASETS}
    plot_cf_figure(grids, args.output / "cf_hyperparam_heatmaps_ndcg-at-10")
