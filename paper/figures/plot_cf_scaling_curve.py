#!/usr/bin/env python
"""Plot collaborative filtering performance against training size (Figs. 1 and 4).

Select configurations by validation score at each size. If a configuration
was run more than once, use the latest run in each split. Sizes whose
val-best configuration has no test result are left out of test plots.

Outputs under --imgs-root (<group>: amazon_and_goodreads_all, amazon_all,
goodreads_all; the win-rate grid of a single --datasets entry goes to <dataset>):
  - --paper-hero: <group>/<split>/cf_scaling_hero_x-<mode>_<metric>[_sel-<metric>].{png,pdf}
  - --win-rate-grid: <group>/<split>/cf_winrate_grid_x-<mode>[_sel-<metric>].{png,pdf}

`plot_entries` draws the win-rate grid of several language models on one dataset
(paper/figures/multi_llm_winrate_figures.py).
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import multiprocessing
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

from paper_tooling.metrics import USER_WISE_METRICS  # noqa: E402
from paper_tooling.pipeline import site_config  # noqa: E402
from paper_tooling.pipeline.commons import sanitize_name  # noqa: E402
from paper_tooling.plotting import LLM_CLASS  # noqa: E402
from paper_tooling.results import (  # noqa: E402
    candidate_digests,
    check_same_candidates,
    compute_per_user_metric_from_csv,
    find_predictions_csv,
    load_aggregate_metric,
    run_predictions_csv,
)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["axes.titleweight"] = "bold"

# Amazon in blues and Goodreads in oranges: three shades for the datasets, the darkest for the family means.
_BLUES, _ORANGES = sns.color_palette("Blues", n_colors=9), sns.color_palette("Oranges", n_colors=9)
FAMILY_COLORS = {"amazon": _BLUES[8], "goodreads": _ORANGES[8]}
DATASETS = {  # results folder -> (label, color)
    "amazon_Digital_Music_gpt-5": ("Digital Music", _BLUES[4]),
    "amazon_Movies_TV_gpt-5": ("Movies & TV", _BLUES[5]),
    "amazon_Toys_Games_gpt-5": ("Toys & Games", _BLUES[6]),
    "goodreads_mystery-thriller-crime_gpt-5": ("Mystery", _ORANGES[4]),
    "goodreads_fantasy-and-paranormal_gpt-5": ("Fantasy", _ORANGES[5]),
    "goodreads_history-and-biography_gpt-5": ("History", _ORANGES[6]),
}
MULTI_MODEL_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f"]
LLM_MODELS = {"test": "azure/gpt-5", "validation": "azure/gpt-5-mini"}  # the paper's zero-shot LLM of each split
FINGERPRINT_KEYS = ("factors", "iterations", "regularization", "alpha")  # match a configuration across splits
WINRATE_METRICS = ("user_wise_mrr", "user_wise_auc", "user_wise_recall_at_10", "user_wise_ndcg_at_10")
MAX_EXTRAPOLATED_X = 1e7  # the multi-model grid draws no projected crossover beyond this size

# Canvas scale for the two page-width paper figures (hero, win-rate grid),
# both designed on a 17in-wide canvas. LaTeX scales each PDF to the page
# width, so a smaller canvas with the same font sizes makes the text larger
# on the page (~10% at 0.9) while the figure keeps its footprint. Margins
# that hold text are set in inches, so they don't shrink with it.
_PAGE_WIDTH_CANVAS_SCALE = 0.9

Curve = tuple[np.ndarray, np.ndarray]  # xs (training sizes, ascending), ys


class View(NamedTuple):
    """What a figure shows: the metric that selects the CF configurations on validation, the split and the unit of
    the training size (users or interactions)."""
    selection: str
    split: str
    axis: str


# ---------------------------------------------------------------------------
# Runs of a results tree (<results root>/<dataset>)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def read_runs(folder: Path, pattern: str) -> dict[Path, dict | None]:
    """The eval stats below `folder` (links followed, each file once) by path; None for one that cannot be read."""
    runs: dict[Path, dict | None] = {}
    seen = set()
    for path in map(Path, sorted(glob.glob(str(folder / "**" / pattern), recursive=True))):
        if (real := path.resolve()) in seen:
            continue
        seen.add(real)
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            runs[path] = None
            continue
        runs[path] = {key: data.get(key) or {} for key in ("eval_metrics", "classifier_details", "data_details")}
        # the order of summarize_best_results.py: the latest run of a configuration counts
        runs[path]["order"] = data.get("results_file_prefix") or "", path.stat().st_mtime, str(real)
    return runs


@functools.lru_cache(maxsize=None)
def _metric_values(folder: Path, pattern: str, metric: str) -> dict[Path, float]:
    """The mean of `metric` of the runs of `read_runs`; prints how many are skipped, unreadable or without it."""
    runs, values = read_runs(folder, pattern), {}
    for path, data in runs.items():
        try:
            value = None if data is None else load_aggregate_metric(path, data, metric)
        except (OSError, ValueError):  # a damaged predictions CSV
            continue
        if value is not None:
            values[path] = value
    if skipped := len(runs) - len(values):
        print(f"  skipped {skipped} of {len(runs)} runs ({pattern}) in {folder}: unreadable or without {metric}")
    return values


def pool_size(details: Mapping) -> int | None:
    """Pool users: n_users - n_test_users - n_validation_users (the paper's Goodreads runs store only n_users, the
    pool)."""
    if details.get("n_users") is None:
        return None
    return details["n_users"] - (details.get("n_test_users") or 0) - (details.get("n_validation_users") or 0)


def training_size(details: Mapping, axis: str) -> int | None:
    """The x value of a CF run on `axis`, or None if the run is on the other axis.

    users: the smaller of the run's cap and the pool. interactions: the number trained on; a run aims at its cap and
    adds whole users until it is met, so a number within 2% (at least 100) of the cap counts as the cap, and one far
    below (an exhausted pool) as it is."""
    if axis == "users":
        pool = pool_size(details)
        if pool is None or details.get("n_train_interactions") is not None:
            return None
        return pool if details.get("n_train_users") is None else min(details["n_train_users"], pool)
    actual, cap = details.get("n_train_interactions_actual"), details.get("n_train_interactions")
    if actual is not None and cap is not None and abs(actual - cap) <= max(100, int(cap * 0.02)):
        return cap
    return actual


CF_RUNS = "*collaborative_filtering*eval_stats.json"


def fingerprint(classifier_details: Mapping) -> tuple:
    return tuple(classifier_details["model_kwargs"].get(key) for key in FINGERPRINT_KEYS)


def _latest_cf_runs(folder: Path, metric: str, axis: str) -> dict[tuple[int, tuple], Path]:
    """(training size, hyperparameters) -> the latest CF run in `folder` that has `metric`."""
    runs, latest = read_runs(folder, CF_RUNS), {}
    for path in _metric_values(folder, CF_RUNS, metric):
        if (n := training_size(runs[path]["data_details"], axis)) is None:
            continue
        key = n, fingerprint(runs[path]["classifier_details"])
        if key not in latest or runs[path]["order"] > runs[latest[key]]["order"]:
            latest[key] = path
    return latest


@functools.lru_cache(maxsize=None)
def best_cf_runs(tree: Path, view: View) -> dict[int, Path]:
    """training size -> the run on `view.split` of the configuration that is best on validation at that size (sizes
    without that run are left out)."""
    scores = _metric_values(tree / "validation", CF_RUNS, view.selection)
    best: dict[int, tuple[float, tuple]] = {}
    for (n, config), path in _latest_cf_runs(tree / "validation", view.selection, view.axis).items():
        if n not in best or scores[path] > best[n][0]:
            best[n] = scores[path], config
    runs = _latest_cf_runs(tree / view.split, view.selection, view.axis)
    return {n: runs[n, config] for n, (_, config) in sorted(best.items()) if (n, config) in runs}


def cf_curve(tree: Path, metric: str, view: View) -> Curve:
    """`metric` of `best_cf_runs` against the training size."""
    values = _metric_values(tree / view.split, CF_RUNS, metric)
    points = [(n, values[path]) for n, path in best_cf_runs(tree, view).items() if path in values]
    return np.array([n for n, _ in points], dtype=float), np.array([y for _, y in points], dtype=float)


def latest_llm_run(tree: Path, split: str, model: str, metric: str) -> tuple[Path, float] | None:
    """(eval stats path, `metric`) of the latest run of LLM `model` on `split`."""
    pattern = f"*{sanitize_name(model, omit_org=True)}_{split}_eval_stats.json"
    runs = read_runs(tree / split, pattern)
    found = [(runs[path]["order"], path, value) for path, value in _metric_values(tree / split, pattern, metric).items()
             if runs[path]["classifier_details"].get("model_name") == model]
    return max(found)[1:] if found else None


@functools.lru_cache(maxsize=None)
def zero_shot_llm(tree: Path, split: str) -> str:
    """The LLM of the Text line: the paper's, or in a tree without a run of it the only LLM (`export_study.py`)."""
    paper = LLM_MODELS[split]
    if read_runs(tree / split, f"*{sanitize_name(paper, omit_org=True)}_{split}_eval_stats.json"):
        return paper
    details = [data["classifier_details"] for data in read_runs(tree / split, "*_eval_stats.json").values() if data]
    models = {found["model_name"] for found in details if found["class_name"].endswith(LLM_CLASS)}
    return models.pop() if len(models) == 1 else paper


def llm_value(tree: Path, metric: str) -> float | None:
    """`metric` of the zero-shot LLM on the test split, the horizontal line of Fig. 1."""
    run = latest_llm_run(tree, "test", zero_shot_llm(tree, "test"), metric)
    return None if run is None else run[1]


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

def crossing(xs: Sequence[float], ys: Sequence[float], target: float) -> tuple[float, str] | None:
    """(x, "interpolated") where the curve, piecewise linear in log x, first reaches `target` (its first point when
    that is above), or (x, "extrapolated") from its last segment when it stays below. None when that segment does not
    rise, or for fewer than two points below `target`."""
    if len(xs) and ys[0] >= target:
        return float(xs[0]), "interpolated"
    if len(xs) < 2:
        return None
    reached = next((k for k in range(1, len(xs)) if ys[k - 1] < target <= ys[k]), None)
    k = len(xs) - 1 if reached is None else reached
    if ys[k] <= ys[k - 1]:
        return None
    t = (target - ys[k - 1]) / (ys[k] - ys[k - 1])
    log_x = np.log10(xs[k - 1]) + t * (np.log10(xs[k]) - np.log10(xs[k - 1]))
    return float(10 ** log_x), "extrapolated" if reached is None else "interpolated"


def mean_curve(curves: list[Curve], n_points: int = 60) -> Curve:
    """Mean of the datasets' curves on a common log-x grid over the range where every one of them has data (empty for
    fewer than two, or without such a range)."""
    curves = [curve for curve in curves if len(curve[0]) >= 2]
    if len(curves) < 2:
        return np.array([]), np.array([])
    log_xs = [np.log10(xs) for xs, _ in curves]
    low, high = max(lx.min() for lx in log_xs), min(lx.max() for lx in log_xs)
    if high <= low:
        return np.array([]), np.array([])
    grid = np.linspace(low, high, n_points)
    return 10 ** grid, np.mean([np.interp(grid, lx, ys) for lx, (_, ys) in zip(log_xs, curves)], axis=0)


# ---------------------------------------------------------------------------
# Axes and files shared by the figures
# ---------------------------------------------------------------------------

def format_n(n: float) -> str:
    for unit, size in (("M", 1_000_000), ("K", 1_000)):
        if n >= size:
            return f"{n / size:.1f}{unit}" if n / size < 10 else f"{int(n / size)}{unit}"
    return str(int(n))


def _x_axis_label(axis: str) -> str:
    return "Train user-item interactions (log-scale)" if axis == "interactions" else "Train users (log-scale)"


def _embolden_1m_tick(ax) -> None:
    """Bold the "1.0M" x-tick label, the headline number of the paper's title.

    Draws the canvas first so the tick labels exist, and resets every label
    to normal weight first: matplotlib reuses tick-label artists positionally
    across a relayout, which would leave a stale bold. Call it after the
    final layout (e.g. after ``subplots_adjust``)."""
    ax.figure.canvas.draw()
    for tick_val, lbl in zip(ax.get_xticks(), ax.get_xticklabels()):
        is_1m = tick_val > 0 and abs(np.log10(tick_val) - 6.0) < 1e-6
        lbl.set_fontweight("bold" if is_1m else "normal")


def _configure_log_x_axis(ax, all_xs: list[float], axis: str) -> None:
    """Log-x training-size axis shared by every panel, with faint vertical gridlines only (horizontal ones compete
    with the curves); set the y-axis after it."""
    ax.set_xscale("log")
    if all_xs:
        ax.set_xlim(min(all_xs) * 0.7, max(all_xs) * 1.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: format_n(int(x)) if x >= 1 else ""))
    ax.set_xlabel(_x_axis_label(axis))
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", which="major", color="0.80", linewidth=0.5, alpha=0.6)
    ax.grid(True, axis="x", which="minor", color="0.85", linewidth=0.3, alpha=0.4)
    if axis == "interactions":
        _embolden_1m_tick(ax)


def _save(fig, out_base: Path, extra_artists=()) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix, options in ((".png", {"dpi": 160}), (".pdf", {})):
        fig.savefig(out_base.with_suffix(suffix), bbox_inches="tight", pad_inches=0.4,
                    bbox_extra_artists=extra_artists, **options)
    print(f"Saved: {out_base.with_suffix('.png')}")
    plt.close(fig)


def selection_suffix(selection: str) -> str:
    return "" if selection == "user_wise_auc" else f"_sel-{USER_WISE_METRICS[selection].slug}"


def _families(trees: list[Path]) -> dict[str, list[Path]]:
    """The trees of each family that has some."""
    families = {family: [tree for tree in trees if tree.name.startswith(f"{family}_")] for family in FAMILY_COLORS}
    return {family: found for family, found in families.items() if found}


def _output_groups(trees: list[Path]) -> dict[str, list[Path]]:
    """Output folder -> trees of a figure: both families together, then each family with at least two datasets."""
    families = _families(trees)
    groups = {"amazon_and_goodreads_all": trees} if len(families) == 2 else {}
    return groups | {f"{family}_all": found for family, found in families.items() if len(found) >= 2}


def _style(tree: Path) -> tuple[str, object]:
    return DATASETS.get(tree.name, (tree.name, "#888888"))


# ---------------------------------------------------------------------------
# Paper-hero plot (Fig. 1).
# ---------------------------------------------------------------------------

# Per-metric y-axis floor, just below the random baseline of this eval design
# (50 candidates, 10 positives, binary labels): ROC AUC=0.50, NDCG@10=0.20
# (exact: E[DCG]=0.2·IDCG since gain=2^label-1), MRR≈0.40, Recall@10=0.20,
# Precision@10=0.20.
_METRIC_YLIM_FLOOR = {
    "user_wise_auc": 0.45,
    "user_wise_ndcg_at_10": 0.18,
    "user_wise_mrr": 0.35,
    "user_wise_recall_at_10": 0.15,
    "user_wise_precision_at_10": 0.15,
}
# Where along the bold mean curve its "Interactions (CF)" label anchors, as a fraction of its log-x span: on the steep
# mid-rise, below the dashed Text line and clear of the crossover star. Amazon's climb starts later.
_HERO_CURVE_LABEL_FRAC = {"amazon": 0.64, "goodreads": 0.5}


def _draw_hero_dataset(ax, tree: Path, curve: Curve, llm: float | None) -> None:
    """The faded background layer of one dataset: CF curve, LLM line and crossing, with a dashed tail to an
    extrapolated one."""
    (xs, ys), color = curve, _style(tree)[1]
    if len(xs) >= 2:
        ax.plot(xs, ys, "-", color=color, linewidth=1.4, alpha=0.40, zorder=2)
        ax.scatter(xs, ys, s=22, color=color, alpha=0.55, edgecolor="white", linewidth=0.5, zorder=2)
    if llm is None:
        return
    ax.axhline(llm, color=color, linestyle="--", linewidth=1.0, alpha=0.42, zorder=1)
    if (found := crossing(xs, ys, llm)) is not None:
        if found[1] == "extrapolated":
            ax.plot([xs[-1], found[0]], [ys[-1], llm], "--", color=color, linewidth=1.2, alpha=0.45, zorder=2)
        ax.scatter([found[0]], [llm], marker="*", s=90, color=color, alpha=0.55, edgecolor="white", linewidth=0.6,
                   zorder=3)


def _draw_hero_family(ax, family: str, mean: Curve, llm: float | None) -> list[float]:
    """The bold foreground of one family: mean CF curve, mean LLM line and their crossing. Returns the x of the
    crossing, for the axis limits."""
    (xs, ys), color = mean, FAMILY_COLORS[family]
    if len(xs):
        ax.plot(xs, ys, "-", color=color, linewidth=3.6, alpha=0.95, zorder=5)
    if llm is None:
        return []
    ax.axhline(llm, color=color, linestyle="--", linewidth=2.4, alpha=0.85, zorder=4)
    # The label hugs the left axis (x in axes-frac, y in data); the legend has no separate handle for this line.
    ax.text(0.012, llm, "Text (zero-shot LLM)", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            color=color, fontsize=12, fontweight="semibold", zorder=6)
    if (found := crossing(xs, ys, llm)) is None:
        return []
    if found[1] == "extrapolated":
        ax.plot([xs[-1], found[0]], [ys[-1], llm], "--", color=color, linewidth=3.0, alpha=0.85, zorder=5)
    ax.scatter([found[0]], [llm], marker="*", s=420, color=color, edgecolor="white", linewidth=1.6, zorder=8)
    return [found[0]]


def _draw_hero_curve_label(ax, mean: Curve, family: str) -> None:
    """Direct label of the bold mean CF curve, along its local slope just
    above the line. Call it after the final axis limits: the angle and
    offset are computed in display space."""
    xs, ys = mean
    if not len(xs):
        return
    logx = np.log10(xs)
    target = logx[0] + _HERO_CURVE_LABEL_FRAC[family] * (logx[-1] - logx[0])
    i = max(1, min(int(np.searchsorted(logx, target)), len(xs) - 2))
    # Local slope in display coords, from the anchor's neighbors.
    x0, y0 = ax.transData.transform((xs[i - 1], ys[i - 1]))
    x1, y1 = ax.transData.transform((xs[i + 1], ys[i + 1]))
    angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    # Offset the text perpendicular to the local slope (in points) so it
    # rides just above the line instead of sitting on it.
    rad, dist = np.radians(angle), 9.0
    ax.annotate("Interactions (CF)", xy=(xs[i], ys[i]), xytext=(-dist * np.sin(rad), dist * np.cos(rad)),
                textcoords="offset points", ha="center", va="center", rotation=angle, rotation_mode="anchor",
                color=FAMILY_COLORS[family], fontsize=12, fontweight="semibold", zorder=6)


def _hero_ylims(panel_ys: list[list[float]], llms: list[float | None], metric: str) -> list[tuple[float, float]]:
    """(ymin, ymax) per panel with one ymin and the mean LLM lines at the same height: line L sits at the fraction
    f = (L - ymin) / (ymax - ymin), for the largest f that keeps every panel's data inside. Each panel's own limits
    when an LLM is missing or a ymax would pass 1."""
    own = [(max(_METRIC_YLIM_FLOOR[metric], min(ys) - 0.02), min(1.0, max(ys) + 0.05)) for ys in panel_ys]
    if None in llms:
        return own
    ymin = min(low for low, _ in own)
    f = min((llm - ymin) / (high - ymin) for llm, (_, high) in zip(llms, own))
    if f <= 0 or max((llm - ymin) / (1.0 - ymin) for llm in llms) > f + 1e-12:
        return own
    return [(ymin, ymin + (llm - ymin) / f) for llm in llms]


def plot_paper_hero(trees: list[Path], metric: str, view: View, out_base: Path) -> None:
    """Fig. 1, one panel per family: the bold mean CF curve and mean zero-shot LLM line with a star at their crossing,
    over the faded curves, LLM lines and crossings of the datasets. Datasets without runs on the axis are skipped."""
    families = _families(trees)
    two = len(families) == 2
    # Both families: the page width at an aspect ratio of 4.85:1.
    fig_h = 3.5 * _PAGE_WIDTH_CANVAS_SCALE if two else 4.0
    fig, axes = plt.subplots(1, len(families), squeeze=False,
                             figsize=(17.0 * _PAGE_WIDTH_CANVAS_SCALE if two else 9.6, fig_h))
    panel_ys, llm_means, means = [], [], []
    for ax, (family, members) in zip(axes[0], families.items()):
        curves, llms = [], []
        for tree in members:
            curve = cf_curve(tree, metric, view)
            if not len(curve[0]):
                print(f"  [paper-hero] skipping {tree.name}: no CF runs on axis={view.axis}")
                continue
            llm = llm_value(tree, metric)
            _draw_hero_dataset(ax, tree, curve, llm)
            curves.append(curve)
            llms += [] if llm is None else [llm]
        mean, mean_llm = mean_curve(curves), float(np.mean(llms)) if llms else None
        star = _draw_hero_family(ax, family, mean, mean_llm)
        # The datasets' extrapolated crossings do not extend the x-axis: they can lie far beyond the data.
        _configure_log_x_axis(ax, [x for xs, _ in [*curves, mean] for x in xs] + star, view.axis)
        panel_ys.append([y for _, ys in [*curves, mean] for y in ys] + llms)
        llm_means.append(mean_llm)
        means.append(mean)
        if two:
            ax.set_title(family.capitalize())
    if all(panel_ys):
        for ax, limits in zip(axes[0], _hero_ylims(panel_ys, llm_means, metric)):
            ax.set_ylim(*limits)
    for ax, mean, family in zip(axes[0], means, families):
        _draw_hero_curve_label(ax, mean, family)
    label = "Mean Reciprocal Rank" if metric == "user_wise_mrr" else USER_WISE_METRICS[metric].label
    axes[0, 0].set_ylabel(f"{view.split.capitalize()} {label}")
    grey = functools.partial(Line2D, [0], [0], color="grey")
    handles = [grey(linewidth=3.0, label="Interactions (mean)"),
               grey(linewidth=1.4, alpha=0.55, label="Interactions (per-dataset)"),
               grey(linestyle="--", linewidth=2.4, label="Text (mean)"),
               grey(linestyle="--", linewidth=1.0, alpha=0.55, label="Text (per-dataset)"),
               grey(marker="*", linestyle="", markersize=14, markeredgecolor="white", markeredgewidth=0.8,
                    label="Crossover")]
    # Legend top 0.70in below the axes bottom, clear of the tick labels and x-label (fixed in inches: their size
    # doesn't scale with fig_h). Compact spacing keeps the one-row legend about as wide as the two panels; a wider
    # legend would set the PDF's width (and so shrink all text on the page).
    placed = (dict(bbox_to_anchor=(0.5, fig.subplotpars.bottom - 0.70 / fig_h), columnspacing=0.7, handlelength=1.3,
                   handletextpad=0.35) if two
              else dict(bbox_to_anchor=(0.5, -0.10), columnspacing=1.2, handletextpad=0.5))
    legend = fig.legend(handles=handles, loc="upper center", ncol=5, framealpha=0.92, **placed)
    _save(fig, out_base, extra_artists=(legend,))


# ---------------------------------------------------------------------------
# Per-user CF-vs-LLM win-rate (Fig. 4).
# ---------------------------------------------------------------------------

_PER_USER: dict[tuple[Path, str], pd.Series] = {}  # (predictions CSV, metric) -> the metric per user
_digests = functools.lru_cache(maxsize=None)(candidate_digests)


@functools.lru_cache(maxsize=None)
def _check_pair(a_csv: Path, b_csv: Path) -> None:
    check_same_candidates(a_csv, b_csv, digests=_digests)


def _load_per_user(csvs: list[Path], metric: str) -> None:
    """Fill `_PER_USER` for `csvs`, several files at a time."""
    missing = [csv for csv in dict.fromkeys(csvs) if (csv, metric) not in _PER_USER]
    if len(missing) > 1:
        with multiprocessing.Pool(min(8, max(1, (os.cpu_count() or 2) // 2), len(missing))) as pool:
            found = pool.starmap(compute_per_user_metric_from_csv, [(csv, metric) for csv in missing])
    else:
        found = [compute_per_user_metric_from_csv(csv, metric) for csv in missing]
    _PER_USER.update({(csv, metric): values for csv, values in zip(missing, found)})


def paired_per_user(cf_csv: Path, llm_csv: Path, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-user metric values of both CSVs on their common users with a value in both (an AUC needs two classes).
    ValueError when a common user has other candidates in each file."""
    _check_pair(cf_csv, llm_csv)
    _load_per_user([cf_csv, llm_csv], metric)
    both = pd.concat([_PER_USER[cf_csv, metric], _PER_USER[llm_csv, metric]], axis=1, join="inner").dropna()
    return both.iloc[:, 0].to_numpy(dtype=float), both.iloc[:, 1].to_numpy(dtype=float)


def winrate(cf_csv: Path, llm_csv: Path, metric: str) -> tuple[float, int]:
    """(mean over users of `1[CF_metric > LLM_metric] + 0.5 · 1[tie]`, number of users) of `paired_per_user`; the
    mean is NaN without users."""
    cf, llm = paired_per_user(cf_csv, llm_csv, metric)
    return float(((cf > llm) + 0.5 * (cf == llm)).mean()) if len(cf) else float("nan"), len(cf)


def winrate_inputs(cf_tree: Path, llm_tree: Path, baseline: str, view: View) -> tuple[dict[int, Path], Path] | None:
    """(training size -> predictions CSV of `best_cf_runs`, predictions CSV of the baseline), or None, with a message,
    when either is missing. `baseline`: an LLM `model_name` (its latest run) or `run:<dir>`, a run folder (absolute, or
    relative to <llm_tree>/<split>/) selected on validation, such as the categorical MLP's."""
    if baseline.startswith("run:"):
        llm_csv = run_predictions_csv(llm_tree / view.split / baseline.removeprefix("run:"))
    else:
        run = latest_llm_run(llm_tree, view.split, baseline, view.selection)
        llm_csv = None if run is None else find_predictions_csv(run[0])
    cf_csvs = {n: csv for n, path in best_cf_runs(cf_tree, view).items() if (csv := find_predictions_csv(path))}
    if not cf_csvs or llm_csv is None:
        print(f"  [winrate] skipping {llm_tree.name}: " + (
            f"no {baseline} run on {view.split}" if cf_csvs else f"no CF runs on axis={view.axis} in {cf_tree.name}"))
        return None
    return cf_csvs, llm_csv


def winrate_curves(entries: Mapping[str, tuple[Path, Path, str]], metric: str, view: View) -> dict[str, Curve]:
    """label -> win-rate curve of each (CF tree, LLM tree, baseline) of `entries` that has the runs for one."""
    inputs = {label: found for label, entry in entries.items() if (found := winrate_inputs(*entry, view))}
    _load_per_user([csv for cf_csvs, llm_csv in inputs.values() for csv in (*cf_csvs.values(), llm_csv)], metric)
    curves = {}
    for label, (cf_csvs, llm_csv) in inputs.items():
        ys = np.array([winrate(csv, llm_csv, metric)[0] for csv in cf_csvs.values()])
        xs = np.array(list(cf_csvs), dtype=float)[~np.isnan(ys)]
        if len(xs) >= 2:
            curves[label] = xs, ys[~np.isnan(ys)]
    return curves


def _draw_family_winrates(ax, trees: list[Path], metric: str, view: View) -> list[str]:
    """One win-rate panel of Fig. 4: faded lines of the datasets and a bold mean per family, with stars at the 50%
    crossings. Returns the families drawn."""
    curves = winrate_curves({tree.name: (tree, tree, zero_shot_llm(tree, view.split)) for tree in trees}, metric, view)
    all_xs: list[float] = []
    drawn = []
    for family, members in _families(trees).items():
        family_curves = []
        for tree in members:
            if tree.name not in curves:
                continue
            (xs, ys), color = curves[tree.name], _style(tree)[1]
            ax.plot(xs, ys, "-", color=color, linewidth=1.4, alpha=0.40, zorder=2)
            ax.scatter(xs, ys, s=22, color=color, alpha=0.55, edgecolor="white", linewidth=0.5, zorder=2)
            if (found := crossing(xs, ys, 0.5)) is not None:
                ax.scatter([found[0]], [0.5], marker="*", s=110, color=color, alpha=0.45, edgecolor="white",
                           linewidth=0.6, zorder=3)
            family_curves.append((xs, ys))
            all_xs.extend(xs)
        if family_curves:
            drawn.append(family)
        xs, ys = mean_curve(family_curves)
        if not len(xs):
            continue
        color = FAMILY_COLORS[family]
        ax.plot(xs, ys, "-", color=color, linewidth=3.6, alpha=0.95, zorder=5)
        all_xs.extend(xs)
        if (found := crossing(xs, ys, 0.5)) is not None:
            if found[1] == "extrapolated":
                ax.plot([xs[-1], found[0]], [ys[-1], 0.5], "--", color=color, linewidth=3.6, alpha=0.85, zorder=5)
                all_xs.append(found[0])
            ax.scatter([found[0]], [0.5], marker="*", s=420, color=color, edgecolor="white", linewidth=1.6, zorder=7)
    _finish_winrate_panel(ax, all_xs, metric, view.axis)
    return drawn


def _finish_winrate_panel(ax, all_xs: list[float], metric: str, axis: str) -> None:
    ax.axhline(0.5, color="dimgrey", linestyle=":", linewidth=2.4, alpha=0.9, zorder=1)
    _configure_log_x_axis(ax, all_xs, axis)
    ax.set_xlabel("")  # one label under the row (_finish_winrate_grid)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(USER_WISE_METRICS[metric].label)


def _finish_winrate_grid(fig, axes, split: str, axis: str, baseline: str) -> None:
    """The y-label of the first panel, and one x-label centered under the row (fig.text: fig.supxlabel lands on the
    tick row). The text margins are fixed in inches."""
    fig_h = fig.get_figheight()
    axes[0].set_ylabel(f"{split.capitalize()} win-rate\n(Interactions vs. {baseline})")
    fig.subplots_adjust(left=0.07, right=0.995, top=1.0 - 0.40 / fig_h, bottom=0.72 / fig_h, wspace=0.12)
    fig.text(0.5, 0.18 / fig_h, _x_axis_label(axis), ha="center", va="center",
             fontsize=plt.rcParams["axes.labelsize"])
    if axis == "interactions":  # again: subplots_adjust relaid out the ticks
        for ax in axes:
            _embolden_1m_tick(ax)


_STAR_HANDLE = functools.partial(Line2D, [0], [0], color="grey", marker="*", linestyle="", markersize=15,
                                 markeredgecolor="white", markeredgewidth=0.8, label="Crossover")


def plot_winrate_grid(trees: list[Path], view: View, out_base: Path) -> None:
    """Fig. 4: one win-rate panel per metric at the hero's width, legend in the first panel."""
    fig, axes = plt.subplots(1, len(WINRATE_METRICS), sharey=True,
                             figsize=(17.0 * _PAGE_WIDTH_CANVAS_SCALE, 4.0 * _PAGE_WIDTH_CANVAS_SCALE))
    families = [_draw_family_winrates(ax, trees, metric, view) for ax, metric in zip(axes, WINRATE_METRICS)][0]
    # A tick at every decade: on panels this narrow LogLocator would label
    # every other one and drop the minor ticks; 9 is its upper bound.
    for ax in axes:
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=9))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs="auto", numticks=9))
    _finish_winrate_grid(fig, axes, view.split, view.axis, "Text")
    handles = [Line2D([0], [0], color=FAMILY_COLORS[family], linewidth=3.0, label=family.capitalize())
               for family in families]
    handles += [Line2D([0], [0], color="grey", linewidth=1.2, alpha=0.55, label="per-dataset"), _STAR_HANDLE()]
    # Frameless 2x2 legend in the top strip of the first panel, which the
    # win-rates (low at small n) leave free; 16pt keeps it inside the ~3.25in panel.
    axes[0].legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=16, columnspacing=0.4,
                   handlelength=0.9, handletextpad=0.3, borderpad=0.4, labelspacing=0.4)
    _save(fig, out_base)


# ---------------------------------------------------------------------------
# Win-rate grid with one bold line per entry: several zero-shot LLMs on ONE dataset (each paired with a CF sweep,
# selected as in Fig. 4), or a single dataset.
# ---------------------------------------------------------------------------

def _draw_winrate_line(ax, label: str, color, curve: Curve, metric: str) -> list[float]:
    """One entry's line and crossover star, and its values printed. Returns the xs to show."""
    xs, ys = curve
    ax.plot(xs, ys, "-", color=color, linewidth=2.6, alpha=0.95, zorder=5)
    ax.scatter(xs, ys, s=60, color=color, edgecolor="white", linewidth=1.2, zorder=6)
    shown, note = list(xs), "none"
    if (found := crossing(xs, ys, 0.5)) is not None:
        x, kind = found
        note = f"{format_n(x)} ({kind})"
        if kind == "extrapolated" and x > MAX_EXTRAPOLATED_X:  # not credible, and would stretch the x-axis
            note += " (not drawn)"
        else:
            if kind == "extrapolated":
                ax.plot([xs[-1], x], [ys[-1], 0.5], "--", color=color, linewidth=2.0, alpha=0.7, zorder=4)
                shown.append(x)
            ax.scatter([x], [0.5], marker="*", s=380, color=color, edgecolor="white", linewidth=1.4, zorder=7)
    print(f"  [winrate] {label:16s} {metric}: " + " ".join(f"{format_n(x)}={y:.3f}" for x, y in zip(xs, ys))
          + f"  crossover={note}")
    return shown


def plot_winrate_lines(curves: Mapping[str, Mapping[str, Curve]], colors: Mapping[str, object], split: str, axis: str,
                       out_base: Path, *, baseline: str = "Text") -> None:
    """The grid of `curves` (metric -> label -> win-rate curve), one panel per metric, legend in the first."""
    fig, axes = plt.subplots(1, len(curves), figsize=(17.0, 4.0), sharey=True)
    for ax, (metric, lines) in zip(axes, curves.items()):
        shown = [x for label, curve in lines.items()
                 for x in _draw_winrate_line(ax, label, colors[label], curve, metric)]
        _finish_winrate_panel(ax, shown, metric, axis)
    _finish_winrate_grid(fig, axes, split, axis, baseline)
    drawn = [label for label in colors if any(label in lines for lines in curves.values())]
    handles = [Line2D([0], [0], color=colors[label], marker="o", linestyle="-", linewidth=2.6, markersize=6,
                      label=label) for label in drawn] + [_STAR_HANDLE()]
    axes[0].legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=11, columnspacing=0.7,
                   handlelength=1.2, handletextpad=0.4, borderpad=0.3, labelspacing=0.3)
    _save(fig, out_base)


def plot_entries(entries: Mapping[str, tuple[Path, Path, str]], view: View, out_base: Path, *,
                 colors: Sequence[object] = MULTI_MODEL_COLORS, baseline: str = "Text") -> None:
    """The grid of `entries`: label -> (CF tree, LLM tree, baseline of `winrate_inputs`)."""
    curves = {metric: winrate_curves(entries, metric, view) for metric in WINRATE_METRICS}
    plot_winrate_lines(curves, dict(zip(entries, colors)), view.split, view.axis, out_base, baseline=baseline)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-hero", action="store_true", help="Fig. 1: --metric against the training size")
    ap.add_argument("--win-rate-grid", action="store_true",
                    help="Fig. 4: per-user win-rates, one panel per metric (MRR, ROC AUC, Recall@10, NDCG@10)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    help="folders under --results-root (default: the paper's six)")
    ap.add_argument("--metric", default="user_wise_auc", choices=USER_WISE_METRICS,
                    help="metric of --paper-hero (default: user_wise_auc)")
    ap.add_argument("--selection-metric", default="user_wise_ndcg_at_10", choices=USER_WISE_METRICS,
                    help="validation metric that picks the CF configuration at each size (default: "
                         "user_wise_ndcg_at_10)")
    ap.add_argument("--splits", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    ap.add_argument("--x-axis-mode", choices=["users", "interactions", "both"], default="both",
                    help="training size in users (runs without a cap, or with one on users) or in interactions (runs "
                         "with a cap on interactions); both: one figure each (default)")
    ap.add_argument("--results-root", type=Path, default=None, help="default: the repository's results/")
    ap.add_argument("--imgs-root", type=Path, default=None, help="default: the repository's imgs/")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if not (args.paper_hero or args.win_rate_grid):
        ap.error("choose a figure: --paper-hero or --win-rate-grid")
    results = args.results_root or site_config.results_dir()
    imgs = args.imgs_root or site_config.repo_root() / "imgs"
    trees = [results / name for name in args.datasets]
    selected = selection_suffix(args.selection_metric)
    axes = ["users", "interactions"] if args.x_axis_mode == "both" else [args.x_axis_mode]
    for view in (View(args.selection_metric, split, axis) for split in args.splits for axis in axes):
        print(f"\n=== {view} ===")
        for group, members in _output_groups(trees).items():
            folder = imgs / group / view.split
            if args.paper_hero:
                name = f"cf_scaling_hero_x-{view.axis}_{USER_WISE_METRICS[args.metric].slug}{selected}"
                plot_paper_hero(members, args.metric, view, folder / name)
            if args.win_rate_grid:
                plot_winrate_grid(members, view, folder / f"cf_winrate_grid_x-{view.axis}{selected}")
        if args.win_rate_grid and len(trees) == 1:
            label, color = _style(trees[0])
            plot_entries({label: (trees[0], trees[0], zero_shot_llm(trees[0], view.split))}, view,
                         imgs / trees[0].name / view.split / f"cf_winrate_grid_x-{view.axis}{selected}", colors=[color])


if __name__ == "__main__":
    main()
