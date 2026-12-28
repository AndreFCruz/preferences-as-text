"""The selected runs of a dataset and their styles, for the paper's tables and plots.

Models go by their label: Text (the LLM), Interactions (collaborative filtering), Categorical (the tag MLP),
Popularity, and the ensembles ("Text + Interactions", ...). Runs of other models are left out.
"""
from __future__ import annotations

import functools
import json
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from paper_tooling.results import find_predictions_csv, load_aggregate_metric, run_eval_stats

# dataset key -> (results folder, label), in the order of the tables and plots
DATASETS: dict[str, tuple[str, str]] = {
    "amazon_toys_games": ("amazon_Toys_Games_gpt-5", "AZ Toys&Games"),
    "amazon_movies_tv": ("amazon_Movies_TV_gpt-5", "AZ Movies&TV"),
    "amazon_digital_music": ("amazon_Digital_Music_gpt-5", "AZ Music"),
    "goodreads_history": ("goodreads_history-and-biography_gpt-5", "GR History"),
    "goodreads_fantasy": ("goodreads_fantasy-and-paranormal_gpt-5", "GR Fantasy"),
    "goodreads_mystery": ("goodreads_mystery-thriller-crime_gpt-5", "GR Thriller"),
}

CLASS_LABELS: dict[str, str] = {
    "CollaborativeFilteringClassifier": "Interactions",
    "SupervisedTabularClassifier": "Categorical",
    "PopularityClassifier": "Popularity",
}
LLM_CLASS = "UserItemInteractionLLMClassifier"  # LLM results have a class name that ends with it
ENSEMBLE_MEMBERS = ("Text", "Interactions", "Categorical")
MODEL_LINESTYLES: dict[str, str] = {"Text": "-", "Categorical": "--", "Interactions": "-.", "Popularity": ":"}
# Link: https://coolors.co/808080-aa4a44-2f8c8c-d08a2e-7c6b73-b55f34-8a7054
MODEL_PALETTE: dict[str, str] = {
    "Popularity": "#808080",
    "Text": "#AA4A44",
    "Interactions": "#2F8C8C",
    "Categorical": "#D08A2E",
    "Text + Interactions": "#7C6B73",
    "Text + Categorical": "#B55F34",
    "Interactions + Categorical": "#808B5D",
    "Text + Interactions + Categorical": "#4D8B6A",
}


def _linked_runs(folder: Path) -> dict[str, list[tuple[Path, dict]]]:
    """label -> [(eval stats path, eval stats)] of the run folders in a selection folder."""
    runs: dict[str, list[tuple[Path, dict]]] = {}
    for run_dir in sorted(path for path in folder.iterdir() if path.is_dir()):
        if (path := run_eval_stats(run_dir)) is None:
            continue
        stats = json.loads(path.read_text())
        name = stats["classifier_details"]["class_name"]
        if label := "Text" if name.endswith(LLM_CLASS) else CLASS_LABELS.get(name):
            runs.setdefault(label, []).append((path, stats))
    return runs


def selected_runs(folder: Path, selection_metric: str) -> dict[str, tuple[Path, dict]]:
    """label -> (eval stats path, eval stats) of a test selection folder of `summarize_best_results.py`. Of several
    LLMs, the one with the best `selection_metric` in the validation selection of the same name: test results never
    choose, so an LLM without one is a ValueError."""
    runs = _linked_runs(folder)
    if len(texts := runs.get("Text", [])) > 1:
        validation = folder.parents[1] / "validation" / folder.name
        scores = {stats["classifier_details"]["model_name"]: load_aggregate_metric(path, stats, selection_metric)
                  for path, stats in _linked_runs(validation).get("Text", [])}

        def validation_score(run: tuple[Path, dict]) -> float:
            name = run[1]["classifier_details"]["model_name"]
            if (score := scores.get(name)) is None:
                raise ValueError(f"{folder} selects {len(texts)} LLMs and {name} has no validation {selection_metric} "
                                 f"in {validation}: test results never select")
            return score

        runs["Text"] = [max(texts, key=validation_score)]
    return {label: found[0] for label, found in runs.items()}


def _ensemble(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Predictions with the mean score of `frames`, one row per user and item, in sorted order."""
    keys = ["user_id", "item_id", "num_profile_interactions"]
    frames = [frame.sort_values(keys).drop_duplicates(keys, keep="last") for frame in frames]
    merged = functools.reduce(
        lambda left, right: left.merge(right, on=keys, how="outer", validate="one_to_one"),
        [frame[[*keys, "label"] if k == 0 else keys].assign(**{f"score_{k}": frame["score"]})
         for k, frame in enumerate(frames)])
    merged["score"] = sum(1.0 / len(frames) * merged[f"score_{k}"] for k in range(len(frames)))
    return merged


def load_predictions(folder: Path, selection_metric: str) -> dict[str, pd.DataFrame]:
    """label -> predictions of the selected runs of a test selection folder and of their ensembles."""
    predictions = {}
    for label, (path, _) in selected_runs(folder, selection_metric).items():
        if (csv := find_predictions_csv(path)) is None:
            raise FileNotFoundError(f"no predictions CSV next to {path}")
        predictions[label] = pd.read_csv(csv, index_col=False)
    members = [label for label in ENSEMBLE_MEMBERS if label in predictions]
    for combination in (c for size in (2, 3) for c in combinations(members, size)):
        predictions[" + ".join(combination)] = _ensemble([predictions[label] for label in combination])
    return predictions


def _visible_y_data(ax: plt.Axes) -> np.ndarray:
    """Y values of the bar tops and line vertices (with seaborn's error bars) inside the x-range of `ax`."""
    xmin, xmax = sorted(ax.get_xlim())
    values = [bar.get_y() + bar.get_height() for bar in ax.patches
              if isinstance(bar, mpatches.Rectangle) and bar.get_height() != 0]
    for line in ax.lines:
        xy = np.asarray(line.get_xydata(), dtype=float).reshape(-1, 2)
        in_range = np.isfinite(xy).all(axis=1) & (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax)
        values.extend(xy[in_range, 1].tolist())
    return np.asarray(values, dtype=float)


def widen_ylim_to_fit_data(axes: Iterable[plt.Axes], *, edge_frac: float = 0.01, margin_frac: float = 0.04) -> None:
    """Widen, never narrow, the hand-picked y-limits so that the frame cuts off no bar, curve or error bar. Axes with
    the same limits are widened together. A side with data outside or within `edge_frac` of the span from the frame
    gets a `margin_frac` pad, rounded outwards, within [0, 1] when data and limits are."""
    groups: dict[tuple[float, float], list[plt.Axes]] = {}
    for ax in axes:
        groups.setdefault(tuple(ax.get_ylim()), []).append(ax)
    for (ymin, ymax), group in groups.items():
        values = np.concatenate([_visible_y_data(ax) for ax in group])
        if values.size == 0:
            continue
        lo, hi = float(values.min()), float(values.max())
        edge = edge_frac * (ymax - ymin)
        widen_lo, widen_hi = lo < ymin + edge, hi > ymax - edge
        if not (widen_lo or widen_hi):
            continue
        span = max(ymax, hi) - min(ymin, lo)
        step = 10.0 ** np.floor(np.log10(span)) / 10
        new_min = round(np.floor((lo - margin_frac * span) / step) * step, 10) if widen_lo else ymin
        new_max = round(np.ceil((hi + margin_frac * span) / step) * step, 10) if widen_hi else ymax
        if lo >= 0 and ymin >= 0:
            new_min = max(new_min, 0.0)
        if hi <= 1 and ymax <= 1:
            new_max = min(new_max, 1.0)
        print(f"Note: widened y-limits ({ymin:g}, {ymax:g}) -> ({new_min:g}, {new_max:g}) on "
              f"{len(group)} panel(s); data spans {lo:.3f}-{hi:.3f}")
        for ax in group:
            ax.set_ylim(new_min, new_max)


def apply_plot_theme() -> None:
    """Set the seaborn theme used by every plot (global state)."""
    sns.set_theme(style="whitegrid", rc={"grid.linestyle": "--", "grid.alpha": 0.7})


def save_fig(fig: plt.Figure, name: str, images_dir: Path) -> None:
    """Save ``all-together_<name>.test`` ("_" in `name` as "-") as PNG and PDF under `images_dir`."""
    images_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        path = images_dir / f"all-together_{name.replace('_', '-')}.test.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved plot to {path.as_posix()}")
