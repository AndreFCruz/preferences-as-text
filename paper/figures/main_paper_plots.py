"""The paper's plots of all six datasets: Fig. 5 and the appendix cold/warm barplots and profile-length plot."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from paper_tooling import plotting
from paper_tooling.metrics import per_user_metric
from paper_tooling.pipeline import site_config
from paper_tooling.results import selected_models_dirname

METRIC_LABELS: dict[str, str] = {
    "roc_auc": "ROC AUC",
    "ndcg_at_10": "NDCG@10",
    "mean_reciprocal_rank": "MRR",
    "recall_at_10": "Recall@10",
}
# Y-limits of the profile-length plot, wide enough for the six datasets.
PROFILE_LENGTH_YLIMS: dict[str, tuple[float, float]] = {
    "roc_auc": (0.45, 1.00),
    "ndcg_at_10": (0.15, 0.85),
    "mean_reciprocal_rank": (0.18, 1.00),
    "recall_at_10": (0.15, 0.80),
}
ENSEMBLES = ["Text", "Text + Categorical", "Text + Interactions", "Interactions + Categorical",
             "Text + Interactions + Categorical"]  # the bars of Fig. 5
LABELS = [label for _, label in plotting.DATASETS.values()]
GROUPS = (3, 3)  # Amazon and Goodreads datasets
DATASETS_SLUG = "_vs_".join(name.split("_", 1)[1] + "_test" for name in plotting.DATASETS)

Predictions = Mapping[str, pd.DataFrame]  # model label -> predictions of one dataset


def _moving_average(df: pd.DataFrame, metric_name: str, max_interactions: int, window: int) -> pd.Series:
    """Mean per-user metric of the users with a profile length within `window` // 2 of each length."""
    lengths = df.groupby("user_id")["num_profile_interactions"].first()
    scores = per_user_metric(df, metric_name)
    means = {}
    for k in range(lengths.min(), max_interactions + 1):
        near = scores[(lengths >= k - window // 2) & (lengths <= min(max_interactions, k + window // 2))]
        if len(near):
            means[k] = near.mean()
    return pd.Series(means)


def plot_by_profile_length(datasets: Sequence[Predictions], images_dir: Path, metric_name: str) -> None:
    """Text and Categorical (the area between them shaded) and Popularity against the profile length, one panel per
    dataset on one y-axis."""
    max_interactions, window = 60, 20
    plotting.apply_plot_theme()
    fig = plt.figure(figsize=(17.0, 2.2), dpi=300)  # the width of Fig. 1 (plot_cf_scaling_curve.py)
    axes = fig.add_gridspec(1, len(datasets), wspace=0.07).subplots(sharey=True)
    for ax, predictions, title in zip(axes, datasets, LABELS):
        curves = {label: _moving_average(predictions[label], metric_name, max_interactions, window)
                  for label in ("Text", "Categorical", "Popularity")}
        for label, curve in curves.items():
            ax.plot(curve.index, curve, color=plotting.MODEL_PALETTE[label], linewidth=2, alpha=0.8,
                    linestyle=plotting.MODEL_LINESTYLES[label], label=label)
        both = pd.concat([curves["Text"], curves["Categorical"]], axis=1, join="inner").dropna()
        ax.fill_between(both.index, both[0], both[1], color="#f8d7da", alpha=0.35, zorder=0)
        ax.set_xlabel("Profile interactions")
        ax.set_title(title, y=1.00)
        ax.set_xlim(5 - 0.5, max_interactions + 0.5)
        ax.set_ylim(*PROFILE_LENGTH_YLIMS[metric_name])
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    plotting.widen_ylim_to_fit_data(axes)
    axes[0].set_ylabel(f"Test {METRIC_LABELS[metric_name]}")
    axes[0].legend(loc="lower right", framealpha=0.8, borderaxespad=0.0)
    fig.tight_layout()
    plotting.save_fig(fig, f"moving-average_multi-datasets_{DATASETS_SLUG}_metric-{metric_name}_"
                      f"up-to-{max_interactions}_window-{window}_text-vs-tabular", images_dir)
    plt.close(fig)


def _user_scores(predictions: Predictions, models: Sequence[str], metric_name: str) -> pd.DataFrame:
    """One row per model and user: the model's label, the user's profile length k and metric score."""
    frames = []
    for label in models:
        users = predictions[label].groupby("user_id")
        frames.append(pd.DataFrame({"label": label, "k": users["num_profile_interactions"].first(),
                                    "score": per_user_metric(predictions[label], metric_name)}))
    return pd.concat(frames, ignore_index=True)


def _draw_bars(ax: plt.Axes, scores: pd.DataFrame, models: Sequence[str], ylim: tuple[float, float], *,
               ylabel: str | None, yticks: bool) -> None:
    """The mean of each model's `scores` with 95% bootstrap intervals."""
    sns.barplot(data=scores[scores["score"].notna()], x="label", y="score", hue="label", order=models,
                hue_order=models, palette={label: plotting.MODEL_PALETTE[label] for label in models},
                estimator=np.mean, errorbar=("ci", 95), seed=0, dodge=False, ax=ax, capsize=0.2,
                err_kws={"linewidth": 1.5, "color": "0.2"}, edgecolor="0.3", linewidth=0.8, alpha=0.9, legend=False)
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.4, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("")
    if yticks:
        ax.tick_params(axis="y", pad=1.5)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_ylabel(ylabel or "")


def _place_in_row(axes: Sequence[plt.Axes], n_windows: int, gaps: tuple[float, float, float]) -> None:
    """Center the panels in one row with `gaps` (between the windows of a dataset, datasets, groups)."""
    first = axes[0].get_position()
    width = np.mean([ax.get_position().width for ax in axes])
    group_ends = np.cumsum(GROUPS) * n_windows
    after = [gaps[2] if k in group_ends else gaps[1] if k % n_windows == 0 else gaps[0] for k in range(1, len(axes))]
    total = len(axes) * width
    for gap in gaps:
        total += after.count(gap) * gap
    x = (1.0 - total) / 2
    for ax, gap in zip(axes, [*after, 0.0]):
        ax.set_position([x, first.y0, width, first.height])
        x += width
        x += gap


def _add_legend(fig: plt.Figure, models: Sequence[str], ncol: int, anchor: tuple[float, float],
                short: bool) -> None:
    names = [label.replace("Categorical", "Categ.").replace("Interactions", "Inter.") if short else label
             for label in models]
    handles = [mpatches.Patch(facecolor=plotting.MODEL_PALETTE[label], edgecolor="0.3", linewidth=0.8, label=name)
               for label, name in zip(models, names)]
    fig.legend(handles=handles, ncol=ncol, bbox_to_anchor=anchor, loc="lower center", frameon=True, framealpha=0.9,
               edgecolor="0.8", columnspacing=1.2, handletextpad=0.5, borderpad=0.3)


def plot_ensembles(datasets: Sequence[Predictions], images_dir: Path, *, stacked: bool) -> None:
    """Fig. 5: the text model and the ensembles by NDCG@10, one panel per dataset; `stacked`: Amazon above Goodreads,
    to fit one column, else all in one row."""
    plotting.apply_plot_theme()
    if stacked:
        fig, grid = plt.subplots(2, 3, figsize=(6.0, 4.6), dpi=300)
        axes = grid.ravel()
    else:
        fig, axes = plt.subplots(1, 6, figsize=(12.15, 2.52), dpi=300)
    for k, (ax, predictions, title) in enumerate(zip(axes, datasets, LABELS)):
        starts_group = k % 3 == 0
        # Equal 0.30 spans: an NDCG gap looks the same in both families.
        _draw_bars(ax, _user_scores(predictions, ENSEMBLES, "ndcg_at_10"), ENSEMBLES,
                   (0.50, 0.80) if k < 3 else (0.40, 0.70), yticks=starts_group,
                   ylabel="Test NDCG@10" if k == 0 or (stacked and starts_group) else None)
        ax.set_title(title, fontsize=10, fontweight="bold")
    plotting.widen_ylim_to_fit_data(axes)
    if stacked:
        fig.tight_layout(rect=[0, 0.06 + 0.045, 1, 1.0])
        fig.subplots_adjust(wspace=0.06)
        positions = [ax.get_position() for ax in axes]
        center = (min(p.x0 for p in positions) + max(p.x1 for p in positions)) / 2  # of the panels, not the figure
        _add_legend(fig, ENSEMBLES, 3, (center, 0.0), short=True)
    else:
        fig.tight_layout(rect=[0, 0.15, 1, 0.92])
        _place_in_row(axes, 1, (0.0, 0.005, 0.045))
        _add_legend(fig, ENSEMBLES, 5, (0.5, 0.05), short=True)
    plotting.save_fig(fig, f"barplots_all-users_{DATASETS_SLUG}_metric-ndcg-at-10_all-ensembles-ndcg-at-10"
                      + ("-stacked" if stacked else ""), images_dir)
    plt.close(fig)


def plot_cold_warm(datasets: Sequence[Predictions], images_dir: Path, metric_name: str, slug: str,
                   ylim: tuple[float, float]) -> None:
    """Two panels per dataset: users with fewer than 10 profile interactions, and with more than 40."""
    models = ["Popularity", "Interactions", "Categorical", "Text", "Text + Interactions + Categorical"]
    windows = [("Cold (k<10)", 1, 9), ("Warm (k>40)", 41, np.inf)]
    plotting.apply_plot_theme()
    fig, axes = plt.subplots(1, 2 * len(datasets), figsize=(12.0, 2.4), dpi=300)
    for k, predictions in enumerate(datasets):
        scores = _user_scores(predictions, models, metric_name)
        for w, (title, low, high) in enumerate(windows):
            ax = axes[2 * k + w]
            first = k == w == 0
            _draw_bars(ax, scores[scores["k"].between(low, high)], models, ylim, yticks=first,
                       ylabel=f"Test {METRIC_LABELS[metric_name]}" if first else None)
            ax.set_title(title, fontsize=8)
    plotting.widen_ylim_to_fit_data(axes)
    fig.tight_layout(rect=[0, 0.15, 1, 0.86])
    _place_in_row(axes, 2, (0.003, 0.012, 0.030))
    for k, label in enumerate(LABELS):
        left, right = axes[2 * k].get_position(), axes[2 * k + 1].get_position()
        fig.text((left.x0 + right.x1) / 2, left.y1 + 0.085, label, ha="center", va="bottom", fontsize=10,
                 fontweight="bold")
    _add_legend(fig, models, len(models), (0.5, 0.05), short=False)
    plotting.save_fig(fig, f"barplots_all-users_{DATASETS_SLUG}_metric-{metric_name}_{slug}-cold-warm", images_dir)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-only", action="store_true", help="only the two layouts of Fig. 5")
    parser.add_argument("--variants", nargs="+", default=["all-selected-models"],
                        help="selection folders (--symlinks-dir of summarize_best_results.py); _sel-<slug> of "
                             "--selection-metric is added")
    parser.add_argument("--metric", default="roc_auc", choices=METRIC_LABELS,
                        help="metric of the profile-length plot (default roc_auc)")
    parser.add_argument("--selection-metric", default="user_wise_ndcg_at_10",
                        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
                        help="metric of the selection (default: the paper's, user_wise_ndcg_at_10)")
    parser.add_argument("--results-root", type=Path, default=None, help="default: the repository's results/")
    parser.add_argument("--imgs-root", type=Path, default=None, help="default: the repository's imgs/")
    args = parser.parse_args()
    results = args.results_root or site_config.results_dir()
    images = args.imgs_root or site_config.repo_root() / "imgs"

    for variant in args.variants:
        variant = selected_models_dirname(variant, args.selection_metric)
        print(f"\n########## Variant: {variant}  metric={args.metric} ##########")
        datasets = [plotting.load_predictions(results / folder / "test" / variant, args.selection_metric)
                    for folder, _ in plotting.DATASETS.values()]
        images_dir = images / "amazon_and_goodreads_all" / "test" / variant
        plot_ensembles(datasets, images_dir, stacked=True)
        plot_ensembles(datasets, images_dir, stacked=False)
        if not args.main_only:
            for metric_name, slug, ylim in [("ndcg_at_10", "ndcg-at-10", (0.08, 0.85)),
                                            ("mean_reciprocal_rank", "mrr", (0.20, 1.00)),
                                            ("roc_auc", "roc-auc", (0.35, 0.97)),
                                            ("recall_at_10", "recall-at-10", (0.08, 0.82))]:
                plot_cold_warm(datasets, images_dir, metric_name, slug, ylim)
            plot_by_profile_length(datasets, images_dir, args.metric)


if __name__ == "__main__":
    main()
