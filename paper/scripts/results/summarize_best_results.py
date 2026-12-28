#!/usr/bin/env python
"""Select the best configuration of each model type on validation and report its validation and test metrics.

Scans --results-dir for *eval_stats.json, keeps per split the results of one evaluation data set (db_hash, users,
eval points), groups them by model type, picks the best configuration on validation, matches it on test and prints a
markdown table; --update-symlinks links the selected run folders and writes SUMMARY.md.

    python paper/scripts/results/summarize_best_results.py --results-dir results/goodreads_mystery-thriller-crime_gpt-5/
    python paper/scripts/results/summarize_best_results.py --results-dir results/amazon_Toys_Games_gpt-5/ --show-config
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from paper_tooling.metrics import USER_WISE_METRICS, compute_per_user_metric_from_df
from paper_tooling.results import (
    RUN_DIRECTORIES,
    find_predictions_csv,
    load_aggregate_metric,
    run_eval_stats,
    selected_models_dirname,
)

STRATIFIED_AUC = "stratified_auc"
METRIC_COLUMNS = [("user_wise_auc", "AUC"), ("user_wise_precision_at_10", "P@10"), ("user_wise_mrr", "MRR"),
                  ("user_wise_ndcg_at_10", "NDCG@10"), (STRATIFIED_AUC, "Strat. AUC (k<80)")]
MLP = "SupervisedTabularClassifier"
CF = "CollaborativeFilteringClassifier"
# The hyperparameters that tell the configurations of a class apart (others have one configuration per model type)
CONFIG_FIELDS = {
    CF: ("factors", "regularization", "alpha", "iterations", "n_train_users", "n_train_interactions"),
    MLP: ("vocabulary_size", "hidden_layer_sizes", "learning_rate_init", "alpha", "max_iter", "train_pairs"),
}
# (field, label) of the Config column
DESCRIPTIONS = {
    CF: (("factors", "factors"), ("regularization", "reg"), ("alpha", "alpha"), ("n_train_users", "train"),
         ("n_train_interactions", "train_inter")),
    MLP: (("scoring_function", "scoring"), ("vocabulary_size", "vocab"), ("regularization_C", "C"),
          ("hidden_layer_sizes", "hidden")),
}


@dataclass(eq=False)
class Run:
    """One eval_stats.json. `details`: its classifier_details with the model_kwargs and the train cap of CF, and the
    base name of the MLP's training pairs."""
    path: Path
    stats: dict
    details: dict = field(init=False)

    def __post_init__(self) -> None:
        details, data = self.stats["classifier_details"], self.stats.get("data_details") or {}
        caps = {key: data.get(key) for key in ("n_train_users", "n_train_interactions")}
        # train_eval_points_path: the key of the paper's runs
        pairs = Path(details.get("train_pairs") or details.get("train_eval_points_path") or "").name
        self.details = {**(details.get("model_kwargs") or {}), **details, **caps, "train_pairs": pairs}
        self.split = self.stats["eval_split"]
        self.data = tuple(data.get(key) for key in ("db_hash", "user_ids_hash", "n_eval_samples"))
        self.order = self.stats.get("results_file_prefix", ""), self.path.stat().st_mtime

    @property
    def model(self) -> str:
        """The model type: a row of the table."""
        name = self.details["class_name"]
        if "LLM" in name:
            return f"LLM ({self.details.get('model_name', 'unknown').split('/', 1)[-1]})"
        if name == "PopularityClassifier":
            return f"Popularity ({self.details.get('popularity_type')})"
        if name == MLP:
            return f"Supervised Tabular ({self.details.get('scoring_function')})"
        return {"RandomClassifier": "Random", CF: "Collaborative Filtering"}.get(name, name)

    @property
    def config(self) -> tuple:
        values = [self.details.get(key) for key in CONFIG_FIELDS.get(self.details["class_name"], ())]
        return tuple(tuple(value) if isinstance(value, list) else value for value in values)

    @property
    def description(self) -> str:
        fields = DESCRIPTIONS.get(self.details["class_name"], ())
        return ", ".join(f"{label}={self.details[key]}" for key, label in fields
                         if self.details.get(key) is not None) or "-"

    def metric(self, name: str) -> float | None:
        if name == STRATIFIED_AUC:
            return stratified_auc(find_predictions_csv(self.path))
        return load_aggregate_metric(self.path, self.stats, name)


def stratified_auc(predictions: Path | None, n_bins: int = 10, max_interactions: int = 80) -> float | None:
    """Mean over `n_bins` equal-frequency bins of the profile length of the mean per-user AUC, so that each stratum
    weighs the same (short profiles far outnumber the others); users with `max_interactions` or more are left out
    (noisy strata). None without predictions."""
    if predictions is None:
        return None
    df = pd.read_csv(predictions)
    users = pd.DataFrame({"auc": compute_per_user_metric_from_df(df, "user_wise_auc"),
                          "k": df.groupby("user_id")["num_profile_interactions"].first()}).dropna()
    users = users[users["k"] < max_interactions]
    if users.empty:
        return None
    return float(users["auc"].groupby(pd.qcut(users["k"], n_bins, duplicates="drop"), observed=True).mean().mean())


# ── Results ──────────────────────────────────────────────────────────────────

def discover_results(results_dir: Path) -> list[Run]:
    """The runs under `results_dir` (links followed, selection folders skipped). A ValueError for a folder or file it
    cannot read: a result left out would look like an experiment that was not run."""
    runs, failed = [], []
    for folder, subfolders, names in os.walk(results_dir, followlinks=True, onerror=failed.append):
        # sorted: of equally good matches the first counts, on every file system
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("all-selected-models"))
        for path in (Path(folder) / name for name in names if name.endswith("eval_stats.json")):
            try:
                runs.append(Run(path, json.loads(path.read_text())))
            except (OSError, ValueError, TypeError, KeyError) as error:
                failed.append(f"{path}: {error!r}")
    if failed:
        raise ValueError(f"cannot read {len(failed)} results ({failed[0]}{', ...' if len(failed) > 1 else ''}): "
                         "make them readable, or move them out of the results folder")
    return runs


def one_data_set(runs: list[Run]) -> list[Run]:
    """The runs of one evaluation data set per split: of several (`Run.data`), the one whose oldest run is the most
    recent, with a warning."""
    kept = []
    for split in sorted({run.split for run in runs}):
        groups: dict[tuple, list[Run]] = {}
        for run in runs:
            if run.split == split:
                groups.setdefault(run.data, []).append(run)
        latest = max(groups, key=lambda data: min(run.order[0] for run in groups[data]))
        for data, dropped in groups.items():
            if data != latest:
                print(f"  WARNING: {split}: dropped {len(dropped)} results on other data (db_hash, users, samples = "
                      f"{data}, not {latest}): {', '.join(sorted({run.model for run in dropped}))}, e.g. "
                      f"{dropped[0].path}", file=sys.stderr)
        kept += groups[latest]
    return kept


def parse_config_filter(text: str) -> tuple[str, str, object]:
    """(class name, field, value) of `CLASS:field=value`; the value is JSON (1.0, true), else a string."""
    name, colon, rest = text.partition(":")
    key, equals, value = rest.partition("=")
    if not (name and colon and key and equals):
        raise ValueError(f"--config-filter takes CLASS_NAME:field=value, not {text!r}")
    try:
        return name, key, json.loads(value)
    except ValueError:
        return name, key, value


# ── Selection ────────────────────────────────────────────────────────────────

def _matching_test_run(run: Run, tests: Mapping[tuple, Run], split_vocabularies: set) -> Run | None:
    """The test run of a validation run's configuration. The MLP's training pairs differ by split (the test run may
    train on val_test_pairs_ files, preferred over val_pairs_ ones, and without the _profile-only suffix), and so does
    the vocabulary size of unclustered tags (`split_vocabularies`: the sizes that occur in one split only)."""
    if run.config in tests or run.details["class_name"] != MLP:
        return tests.get(run.config)

    def across_splits(other: Run) -> tuple:
        vocabulary, *rest, pairs = other.config
        return ("unclustered" if vocabulary in split_vocabularies else vocabulary, *rest,
                pairs.replace("_profile-only", "").replace("val_test_pairs_", "val_pairs_"))

    found = [test for test in tests.values() if across_splits(test) == across_splits(run)]
    return max(found, key=lambda test: "val_test_pairs_" in test.details["train_pairs"], default=None)


def _select(model: str, validation: dict[tuple, Run], tests: dict[tuple, Run], metric: str
            ) -> tuple[Run | None, Run | None]:
    """(validation run, test run) of the best configuration on validation, or the next best one that has a test run.
    A model's only configuration needs no ranking; a ValueError when several cannot be ranked on validation: test
    scores never choose."""
    if not validation:
        if len(tests) > 1:
            raise ValueError(f"{model} has {len(tests)} test configurations and no validation results: evaluate them "
                             "on validation, or filter all but one out")
        return None, next(iter(tests.values()))
    ranked = list(validation.values())
    if len(ranked) > 1:
        scores = {run: run.metric(metric) for run in tqdm(ranked, desc=f"  {model}: {metric}", unit="cfg")}
        if missing := sum(score is None for score in scores.values()):
            raise ValueError(f"{missing} of the {len(ranked)} validation configurations of {model} have no {metric} "
                             "(no predictions CSV) to rank them by")
        ranked.sort(key=scores.__getitem__, reverse=True)
    vocabularies = [{run.config[0] for run in runs.values() if run.config} for runs in (validation, tests)]
    for run in ranked:
        if (test := _matching_test_run(run, tests, vocabularies[0] ^ vocabularies[1])) is not None:
            if run is not ranked[0]:
                print(f"  WARNING: {model}: best val config ({ranked[0].description}) has no matching test config; "
                      f"falling back to next-best matchable config ({run.description})", file=sys.stderr)
            return run, test
    if tests:
        print(f"  WARNING: {model}: no val config has a matching test config", file=sys.stderr)
    return ranked[0], None


def find_best_results(runs: list[Run], metric: str) -> list[dict]:
    """One row per model type: `_select` over the latest run of each configuration in each split."""
    models: dict[str, dict[str, dict[tuple, Run]]] = {}
    for run in runs:
        latest = models.setdefault(run.model, {"validation": {}, "test": {}})[run.split]
        if run.config not in latest or run.order > latest[run.config].order:
            latest[run.config] = run
    rows = []
    for model, found in sorted(models.items()):
        validation, test = _select(model, found["validation"], found["test"], metric)
        rows.append({
            "model": model + ("" if validation else " *"), "config": (validation or test).description,
            "validation": validation, "test": test, "n_configs": len(set(found["validation"]) | set(found["test"])),
            "metrics": {split: {name: run.metric(name) if run else None for name, _ in METRIC_COLUMNS}
                        for split, run in (("validation", validation), ("test", test))}})
    return sorted(rows, key=lambda row: row["metrics"]["validation"].get(metric) or -999, reverse=True)


# ── Output ───────────────────────────────────────────────────────────────────

def format_markdown(rows: list[dict], show_config: bool) -> str:
    """`rows` of `find_best_results` as a markdown table."""
    n_left = 1 + show_config  # Model and Config are left-aligned, the numbers right-aligned
    table = [["Model", *(["Config"] if show_config else []),
              *(f"{side} {label}" for side in ("Val", "Test") for _, label in METRIC_COLUMNS), "# Configs"]]
    for row in rows:
        values = [value for split in ("validation", "test") for value in row["metrics"][split].values()]
        table.append([row["model"], *([row["config"]] if show_config else []),
                      *("-" if value is None else f"{value:.4f}" for value in values), str(row["n_configs"])])
    widths = [max(map(len, column)) for column in zip(*table)]
    lines = ["| " + " | ".join(cell.ljust(w) if i < n_left else cell.rjust(w)
                               for i, (cell, w) in enumerate(zip(cells, widths))) + " |" for cells in table]
    lines.insert(1, "| " + " | ".join("-" * w if i < n_left else "-" * (w - 1) + ":"
                                      for i, w in enumerate(widths)) + " |")
    if any(row["validation"] is None for row in rows):
        lines += ["", "*\\* The only configuration of its model: no validation results to select on*"]
    return "\n".join(lines)


def _summary(rows: list[dict], results_dir: Path, name: str, metric: str, filters: list[str]) -> str:
    """SUMMARY.md of a selection folder: what was selected how, the table and the selected run folders."""
    folders = [f"| {row['model']} | " + " | ".join(f"`{row[split].path.parent.name}`" if row[split] else "-"
                                                   for split in ("validation", "test")) + " |" for row in rows]
    return "\n".join([
        f"# Best Model Selection: {name}", "", f"**Source**: `{results_dir}`  ", f"**Selection metric**: `{metric}`  ",
        *([f"**Config filters**: `{'; '.join(filters)}`  "] if filters else []),
        f"**Generated**: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}", "", format_markdown(rows, True), "",
        RUN_DIRECTORIES, "", "| Model | Validation | Test |", "| ----- | ---------- | ---- |", *folders, ""])


def update_symlinks(rows: list[dict], results_dir: Path, name: str, metric: str, *, filters: list[str] = (),
                    dry_run: bool = False) -> None:
    """Link each selected run folder in ``<split>/<name>/`` of `results_dir` and write SUMMARY.md there. A selection
    links folders by name: a ValueError, before any change, for a folder with several runs (`run_eval_stats`) or two
    selected folders of one name."""
    selection = {}
    for split in ("validation", "test"):
        runs = [row[split].path.parent for row in rows if row[split]]
        for folder in runs:
            run_eval_stats(folder)
        links = {folder.name: folder for folder in runs}
        if len(links) < len(set(runs)):
            raise ValueError(f"two of the selected {split} run folders have the same name, which their links would "
                             f"share: rename one of {', '.join(map(str, runs))}")
        if links and (results_dir / split).is_dir():
            selection[results_dir / split / name] = links
    for folder, links in selection.items():
        print(f"{'Would link' if dry_run else 'Linking'} in {folder}: {', '.join(sorted(links))}", file=sys.stderr)
        if dry_run:
            continue
        folder.mkdir(exist_ok=True)
        for old in folder.iterdir():
            if old.is_symlink():
                old.unlink()
        for link, target in links.items():
            (folder / link).symlink_to(os.path.relpath(target, folder))
        (folder / "SUMMARY.md").write_text(_summary(rows, results_dir, name, metric, filters))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, required=True, help="folder to search for *eval_stats.json files")
    parser.add_argument("--metric", "--selection-metric", dest="metric", default="user_wise_ndcg_at_10",
                        choices=USER_WISE_METRICS, help="selection metric (default: user_wise_ndcg_at_10)")
    parser.add_argument("--show-config", action="store_true", help="show the hyperparameters of each best config")
    parser.add_argument("--config-filter", action="append", default=[], metavar="CLASS_NAME:FIELD=VALUE",
                        help="keep only the results of a class with this hyperparameter or train cap, e.g. "
                             "CollaborativeFilteringClassifier:n_train_interactions=1000000 (repeatable)")
    parser.add_argument("--update-symlinks", action="store_true",
                        help="link the best run of each model in <split>/<symlinks-dir>_sel-<metric>/")
    parser.add_argument("--symlinks-dir", default="all-selected-models",
                        help="base name of the selection folders, before _sel-<metric> (default: all-selected-models)")
    parser.add_argument("--dry-run", action="store_true", help="with --update-symlinks: only show the links")
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        sys.exit(f"error: {args.results_dir} is not a directory")
    try:
        filters = [parse_config_filter(text) for text in args.config_filter]
        name = selected_models_dirname(args.symlinks_dir, args.metric)
        runs = one_data_set(discover_results(args.results_dir))
        for class_name, key, value in filters:
            runs = [run for run in runs if run.details["class_name"] != class_name or run.details.get(key) == value]
        if not runs:
            raise ValueError(f"no results in {args.results_dir}{' after the config filters' if filters else ''}")
        rows = find_best_results(runs, args.metric)
        print(format_markdown(rows, args.show_config))
        if args.update_symlinks:
            update_symlinks(rows, args.results_dir, name, args.metric, filters=args.config_filter,
                            dry_run=args.dry_run)
    except ValueError as error:
        sys.exit(f"error: {error}; no link was changed")


if __name__ == "__main__":
    main()
