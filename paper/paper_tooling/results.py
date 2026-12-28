"""Read the results of the paper's runs: run folders, their predictions and the selections of the best runs.

A run folder holds `<prefix>_eval_stats.json` and `<prefix>_predictions.csv` (`paper_tooling.pipeline.eval_artifacts`).
A selection folder of `summarize_best_results.py` links the selected run folders and lists them in SUMMARY.md.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from textprefbench import fileio

from paper_tooling.metrics import USER_WISE_METRICS, compute_per_user_metric_from_df

RUN_DIRECTORIES = "## Run Directories"  # the SUMMARY.md section of the selected run folders


def selected_models_dirname(base: str = "all-selected-models", selection_metric: str = "user_wise_auc") -> str:
    """`<base>_sel-<slug of selection_metric>`, e.g. all-selected-models_sel-auc; a `base` that already ends with
    that suffix is returned as is, and one with another metric's suffix is a ValueError."""
    suffix = f"_sel-{USER_WISE_METRICS[selection_metric].slug}"
    if base.endswith(suffix):
        return base
    if "_sel-" in base:
        raise ValueError(f"{base!r} names another selection metric than {selection_metric}: drop its _sel- suffix")
    return base + suffix


def compute_per_user_metric_from_csv(csv_path: Path, metric: str) -> pd.Series:
    """`compute_per_user_metric_from_df` of a predictions CSV."""
    return compute_per_user_metric_from_df(
        pd.read_csv(csv_path, index_col=False, usecols=["user_id", "score", "label"]), metric)


def candidate_digests(csv_path: Path) -> pd.Series:
    """``user_id`` -> digest of the user's candidates (item_id and label rows, in file order) in a predictions CSV.
    Equal digests: both files score the same candidates of that user in the same order, the order in which the
    paper's metrics break ties."""
    df = pd.read_csv(csv_path, index_col=False, usecols=["user_id", "item_id", "label"],
                     dtype={"user_id": str, "item_id": str})
    rows = (df["item_id"] + "\t" + df["label"].astype(int).astype(str)).groupby(df["user_id"], sort=False)
    return rows.agg(lambda g: hashlib.sha256("\n".join(g).encode()).hexdigest())


def check_same_candidates(*csvs: Path, digests=candidate_digests) -> None:
    """Raise ValueError when a user of two or more predictions CSVs has other candidates, or the same in another
    order, in one of them: per-user comparisons of the files would then compare different items (e.g. runs on
    datasets built from different profile sets) or break ties differently. Users of one file only are fine. Each
    file is compared, for each of its users, with the first file that has the user."""
    first: dict[str, tuple[str, Path]] = {}  # user: (digest, the first CSV with the user)
    common, differ = set(), {}
    for csv in csvs:
        for user, digest in digests(csv).items():
            if user not in first:
                first[user] = digest, csv
                continue
            common.add(user)
            if digest != first[user][0]:
                differ.setdefault(user, (first[user][1], csv))
    if differ:
        a_csv, b_csv = next(iter(differ.values()))
        raise ValueError(f"{len(differ)} of {len(common)} common users have other candidates (or another row order) "
                         f"in {a_csv} than in {b_csv}: compare runs on the same dataset (run CF and popularity on "
                         "each dataset)")


def run_eval_stats(run_dir: Path) -> Path | None:
    """The eval stats of the run in a selected run folder (None if it has none; OSError for a folder it cannot read).
    A selection (`summarize_best_results.py`) links run folders, not files: a folder with several runs' eval stats
    (one --results-dir reused for several configurations) is a ValueError, since nothing says which run it
    selected."""
    files = sorted(Path(run_dir) / name for name in os.listdir(run_dir) if name.endswith("eval_stats.json"))
    if len(files) > 1:
        raise ValueError(f"{run_dir} holds the results of {len(files)} runs ({files[0].name}, {files[1].name}, ...) "
                         "and a selection links folders: give each configuration its own --results-dir")
    return files[0] if files else None


def selected_runs(folder: Path) -> dict[str, Path]:
    """{model row: run folder} of a selection folder of `summarize_best_results.py` in validation/ or test/: the
    runs its SUMMARY.md lists for that split; {} without a SUMMARY.md."""
    folder = Path(folder)
    if not (folder / "SUMMARY.md").is_file():
        return {}
    table = (folder / "SUMMARY.md").read_text().partition(RUN_DIRECTORIES)[2]
    rows = [[cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
            for line in table.splitlines() if line.startswith("|")]
    column = {"validation": 1, "test": 2}[folder.parent.name]
    return {row[0].removesuffix(" *"): folder / row[column] for row in rows[2:] if row[column] != "-"}


def find_predictions_csv(eval_stats_path: Path) -> Path | None:
    """``<prefix>_predictions.csv`` next to ``<prefix>_eval_stats.json``, or None."""
    path = eval_stats_path.with_name(eval_stats_path.name.removesuffix("_eval_stats.json") + "_predictions.csv")
    return path if path.exists() else None


def run_predictions_csv(run_dir: Path) -> Path | None:
    """The predictions of the run in a selected run folder (`run_eval_stats`)."""
    stats = run_eval_stats(run_dir)
    return None if stats is None else find_predictions_csv(stats)


def _write_sidecar(path: Path, means: dict) -> None:
    with contextlib.suppress(OSError):  # only a cache
        fileio.write_json_atomic(path, means)


RANKING_VERSION = 1         # the tie order of the means computed here
STORED_RANKING_VERSION = 1  # the tie order of the means in eval_metrics: the paper's


def load_aggregate_metric(eval_stats_path: Path, eval_stats: Mapping, metric: str, *,
                          write_cache: bool = True) -> float | None:
    """The mean over users of `metric` for one run: from its ``eval_metrics``, else its sidecar, else computed from
    its predictions CSV (and cached in the sidecar, ``<prefix>_user_wise_extras.json``); None when all are
    missing. A ranking mean of another tie order than RANKING_VERSION (`reproduce_paper.py --ties average`) is computed
    again where the predictions exist."""
    stored = (eval_stats.get("eval_metrics") or {}).get(metric)
    if metric == "user_wise_auc":
        return None if stored is None else float(stored)
    prefix = eval_stats_path.name.removesuffix("_eval_stats.json")
    sidecar, cached = eval_stats_path.with_name(f"{prefix}_user_wise_extras.json"), {}
    if stored is not None:
        entry = {"mean": stored, "ranking_version": STORED_RANKING_VERSION}
    else:
        cached = fileio.read_json(sidecar) or {}
        entry = cached.get(metric)
    if entry and entry.get("ranking_version") == RANKING_VERSION:
        return float(entry["mean"])
    csv = find_predictions_csv(eval_stats_path)
    if csv is None:  # the paper archive stores only the means of most sweep runs
        return float(entry["mean"]) if entry else None
    mean = float(compute_per_user_metric_from_csv(csv, metric).mean())
    if write_cache and not entry:
        cached[metric] = {"mean": mean, "ranking_version": RANKING_VERSION}
        _write_sidecar(sidecar, cached)
    return mean
