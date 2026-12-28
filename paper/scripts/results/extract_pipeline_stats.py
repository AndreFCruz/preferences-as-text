#!/usr/bin/env python3
"""Print one line of pipeline statistics per dataset (interaction counts, API usage) of the selected runs.

Read only: walks ``results/<dataset>/{test,validation}/<symlinks-dir>_sel-<slug>/`` (written by
summarize_best_results.py) and the step-0 split-stats log (``paper/scripts/print_split_stats.py``).

| Quantity | Source |
|---|---|
| eval interactions (test, val) | ``data_details.n_eval_samples`` of a selected run |
| CF train interactions | pool plus profile rows of the selected CF run (below); none without one |
| SupTab train interactions | ``classifier_details.training_stats`` of the selected interaction_mlp test run |
| LLM usage (test, val) | ``api_stats``: ``total_cost``, or calls and tokens for runs of the package (no cost) |

CF pool: ``splits.train.interactions_total`` of the step-0 log, or with a train cap the run's
``n_train_interactions_actual``. Profile rows: its ``n_profile_interactions_actual``, or for older runs the log's
``splits.test.interactions_profile``, marked as an estimate (it counts users that step 1.1 removed).

    python paper/scripts/results/extract_pipeline_stats.py --all
    python paper/scripts/results/extract_pipeline_stats.py --dataset-dir results/amazon_Digital_Music_gpt-5
    python paper/scripts/results/extract_pipeline_stats.py --all --selection-metric user_wise_ndcg_at_10 \
        --symlinks-dir all-selected-models-cf-train-interactions-1M
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from paper_tooling.results import run_eval_stats, selected_models_dirname, selected_runs

DATASETS = [
    "goodreads_fantasy-and-paranormal_gpt-5",
    "goodreads_history-and-biography_gpt-5",
    "goodreads_mystery-thriller-crime_gpt-5",
    "amazon_Toys_Games_gpt-5",
    "amazon_Movies_TV_gpt-5",
    "amazon_Digital_Music_gpt-5",
]


def selected_stats(dataset_dir: Path, split: str, variant: str) -> dict[str, dict]:
    """model row -> eval stats of the runs of a selection folder; {} with a warning where there is none."""
    folder = dataset_dir / split / variant
    if not folder.is_dir():
        found = sorted(path.name for path in folder.parent.glob("all-selected-models*_sel-*"))
        print(f"WARNING: {dataset_dir.name}: no selection directory {split}/{variant}; found "
              f"{', '.join(found) or 'none'} (pass --symlinks-dir and --selection-metric)", file=sys.stderr)
    return {model: json.loads(stats.read_text()) for model, run in selected_runs(folder).items()
            if (stats := run_eval_stats(run)) is not None}


def step0_splits(dataset_dir: Path) -> dict[str, dict]:
    """The split statistics of the newest step-0 log (a job's stdout, a JSON object) outside the test/ and validation/
    runs; {} without one."""
    logs = [path for path in dataset_dir.rglob("log.*.0.out") if not {"test", "validation"} & set(path.parts)]
    for path in sorted(logs, key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            return json.loads(path.read_text())["eval_split"]["splits"]
        except (ValueError, KeyError, TypeError):  # the log of another job
            continue
    return {}


def cf_train_interactions(run: dict, step0: dict[str, dict]) -> tuple[int, bool] | None:
    """(interactions the selected CF run was fitted on: its pool plus the test users' profile rows, whether the latter
    are the step-0 log's estimate), or None if unknown."""
    details = run["data_details"]
    capped = details.get("n_train_users") is not None or details.get("n_train_interactions") is not None
    pool = (details.get("n_train_interactions_actual") if capped
            else step0.get("train", {}).get("interactions_total"))
    profile = details.get("n_profile_interactions_actual")
    if estimated := profile is None:
        profile = step0.get("test", {}).get("interactions_profile")
    return None if pool is None or profile is None else (pool + profile, estimated)


def llm_usage(api: dict) -> str:
    """The cost of a finished LLM run; for runs of the package, which record no prices (total_cost null), its API
    calls and token totals."""
    if (cost := api.get("total_cost")) is not None:
        return f"${cost:,.2f}" + (" (0 API calls, cached)" if cost == 0 else "")
    if (calls := api.get("num_api_calls")) is None:
        return "cost not recorded"
    prompt, completion = api.get("total_prompt_tokens"), api.get("total_completion_tokens")
    tokens = "" if prompt is None else f", {prompt:,} prompt and {completion:,} completion tokens"
    return f"{calls:,} API calls{tokens} (cost not recorded)"


def stats_line(dataset_dir: Path, variant: str) -> str:
    """The statistics of one dataset as an italic line."""
    runs = {split: selected_stats(dataset_dir, split, variant) for split in ("test", "validation")}
    parts = []
    for split, name in (("test", "test"), ("validation", "val")):
        counts = [n for run in runs[split].values() if (n := run["data_details"].get("n_eval_samples"))]
        if counts:
            parts.append(f"{name} eval interactions {counts[0]:,}")
    if (cf := runs["test"].get("Collaborative Filtering")) and (
            found := cf_train_interactions(cf, step0_splits(dataset_dir))):
        estimate = " (estimate: may include users removed at step 1.1)" if found[1] else ""
        parts.append(f"CF train interactions {found[0]:,}{estimate}")
    if mlp := runs["test"].get("Supervised Tabular (interaction_mlp)"):
        pairs = mlp["classifier_details"]["training_stats"]
        parts.append(f"SupTab (interaction_mlp) train interactions: {pairs['n_positive']:,} positive + "
                     f"{pairs['n_negative']:,} negative")
    llms = []
    for split, name, preferred in (("test", "test", "LLM (gpt-5)"), ("validation", "val", "LLM (gpt-5-mini)")):
        models = sorted((model for model in runs[split] if model.startswith("LLM (")),
                        key=lambda model: model != preferred)
        if models:
            usage = llm_usage(runs[split][models[0]].get("api_stats", {}))
            llms.append(f"{name} LLM {models[0].removeprefix('LLM ')} {usage}")
    if llms:
        parts.append("; ".join(llms))
    return f"*Pipeline stats: {'; '.join(parts) or '(no data available yet)'}.*"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="the six datasets under --results-root")
    group.add_argument("--dataset-dir", type=Path, help="one dataset directory of results/")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--selection-metric", default="user_wise_ndcg_at_10",
                        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
                        help="--selection-metric of summarize_best_results.py (default: user_wise_ndcg_at_10)")
    parser.add_argument("--symlinks-dir", default="all-selected-models",
                        help="--symlinks-dir of summarize_best_results.py (default: all-selected-models)")
    args = parser.parse_args()
    variant = selected_models_dirname(args.symlinks_dir, args.selection_metric)
    for folder in [args.results_root / name for name in DATASETS] if args.all else [args.dataset_dir]:
        if not folder.is_dir():
            print(f"WARNING: dataset dir not found: {folder}", file=sys.stderr)
            continue
        print(f"### {folder.name}\n{stats_line(folder, variant)}\n")


if __name__ == "__main__":
    main()
