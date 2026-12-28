#!/usr/bin/env python3
"""Write a study made with `textprefbench` (any model) as the results folder that `reproduce_paper.py` reads, to
draw the paper's figures and tables from it.

    python paper/figures/export_study.py --linked full --study runs/study --run runs/text --out runs/results
    python paper/figures/reproduce_paper.py --archive runs/results --output out --ties average

--study is the --out of `textprefbench tune`, with the CF grid at every training size, the MLP and popularity
selected; --run is the --out of `textprefbench run` on the test split. Every train fit becomes a validation run with
its mean metrics, and every selected configuration a test run with its predictions. The scores are on the paper's
scales, which the ensembles average: popularity as log counts and CF where it leaves [0, 1], both min-max scaled per
user.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from textprefbench import tune
from textprefbench.data import Benchmark, load
from textprefbench.errors import TextPrefBenchError
from textprefbench.fileio import check_private, make_private_dirs

from paper_tooling import plotting
from paper_tooling.experiments import LLM_CLASS_NAME, paper_popularity, user_rows
from paper_tooling.metrics import USER_WISE_METRICS
from paper_tooling.pipeline.commons import failed, sanitize_name

FILE_NAMES = {"cf": "collaborative_filtering_baseline", "cf_default": "collaborative_filtering_baseline",
              "mlp": "supervised_tabular_baseline", "popularity": "review_count_baseline"}
CLASS_NAMES = {"collaborative_filtering_baseline": "CollaborativeFilteringClassifier",
               "supervised_tabular_baseline": "SupervisedTabularClassifier",
               "review_count_baseline": "PopularityClassifier"}
TABLE_CAPS = {"100K": "cf-100000", "1M": "cf-1000000"}  # of the tables and Fig. 5 (1M)


def results_folder(dataset: str) -> str | None:
    """The paper's results folder of a benchmark dataset."""
    return next((folder for key, (folder, _) in plotting.DATASETS.items() if dataset.startswith(key)), None)


def write_run(folder: Path, name: str, split: str, details: dict, data: dict, means: dict) -> None:
    """The eval stats of one run; `means`: by the package's metric names."""
    folder.mkdir(parents=True)
    stats = {"eval_metrics": {key: means[names.package] for key, names in USER_WISE_METRICS.items()
                              if names.package in means},
             "classifier_details": details, "data_details": data, "results_file_prefix": f"{name}_{split}"}
    (folder / f"{name}_{split}_eval_stats.json").write_text(json.dumps(stats))


def fit_details(result: dict) -> tuple[str, dict, dict]:
    """(file name, classifier_details, data_details) of a `tune fit` result."""
    name, config = FILE_NAMES[result["method"]], dict(result["config"])
    data = {}
    if cap := config.pop("max_interactions", None):
        data = {"n_train_interactions": cap, "n_train_interactions_actual": result["settings"]["n_interactions"]}
    return name, {"class_name": CLASS_NAMES[name], "model_kwargs": config}, data


def paper_scores(method: str, scores: np.ndarray, users: np.ndarray) -> np.ndarray:
    """`scores` of the package on the paper's scale."""
    if method == "popularity":
        return paper_popularity(scores, users)
    if method not in ("cf", "cf_default"):
        return scores
    scores = scores.copy()
    for rows in user_rows(users):
        low, high = scores[rows].min(), scores[rows].max()
        if low < 0 or high > 1:
            scores[rows] = 0 if high == low else (scores[rows] - low) / (high - low)
    return scores


def export_dataset(bench: Benchmark, dataset: str, study: Path, run: Path, rows: list, out: Path) -> pd.DataFrame:
    """Write the runs of one dataset below `out`; returns its popularity by profile length (validation users)."""
    for path in sorted(study.glob(f"*/{dataset}/train/*.json")):
        result = json.loads(path.read_text())
        if result["method"] in FILE_NAMES:
            name, details, data = fit_details(result)
            folder = out / "validation" / f"{result['grid']}_{result['grid_index']:03d}"
            write_run(folder, name, "validation", details, data, result["means"])
    lengths = {split: bench.history(dataset, split).groupby("user_id").size() for split in ("train", "test")}
    folders = {}
    for row in rows:
        users = row.candidates.user_id.to_numpy(dtype=object)
        if row.method.startswith("text_"):
            method, model = "text", json.loads((run / "run-test.json").read_text())["model"]
            name = sanitize_name(model, omit_org=True)
            details, data, means = {"class_name": LLM_CLASS_NAME, "model_name": model}, {}, row.result
        else:
            file = study / row.method / dataset / "test" / f"{row.settings['config_id']}.json"
            result = json.loads(file.read_text())
            method, means = result["method"], result["means"]
            name, details, data = fit_details(result)
        folder = folders[row.method] = out / "test" / row.method
        write_run(folder, name, "test", details, data, {key: value["mean"] if isinstance(value, dict) else value
                                                        for key, value in means.items()})
        row.candidates.assign(score=paper_scores(method, np.asarray(row.scores, dtype=float), users),
                              num_profile_interactions=lengths["test"][users].to_numpy(),
                              ).to_csv(folder / f"{name}_test_predictions.csv", index=False)
    for label, grid in TABLE_CAPS.items():
        selection = out / "test" / f"all-selected-models-cf-train-interactions-{label}_sel-ndcg-at-10"
        selection.mkdir()
        for key, folder in folders.items():
            if key in (grid, "mlp", "popularity") or key.startswith("text_"):
                (selection / key).symlink_to(Path("..") / key)
    liked = bench.candidates(dataset, "train").query("label == 1").merge(bench.items(dataset), on="item_id")
    popularity = liked.groupby(liked.user_id.map(lengths["train"]).rename("num_profile_interactions")).rating_count
    return popularity.agg(["mean", "size"]).reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=None, help="benchmark download (default: as `textprefbench` finds it)")
    parser.add_argument("--linked", default=None, help="output of `textprefbench link rebuild`, as given to `tune`")
    parser.add_argument("--study", type=Path, required=True, help="the --out of `textprefbench tune`")
    parser.add_argument("--run", type=Path, required=True, help="the --out of `textprefbench run`")
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    args = parser.parse_args(argv)
    try:
        check_private(args.out, "--out", "write it elsewhere")  # the predictions name users
        bench = load(args.data, linked=args.linked)
        rows = tune.collect(bench, args.study, runs={"text_llm": args.run})
        make_private_dirs(args.out / "figure_inputs")
        popularity = []
        for dataset in sorted({row.dataset for row in rows}):
            folder = results_folder(dataset)
            found = [row for row in rows if row.dataset == dataset]
            bins = export_dataset(bench, dataset, args.study, args.run, found, args.out / "results" / folder)
            popularity.append(bins.assign(dataset=folder))
            print(f"{dataset}: {', '.join(row.method for row in found)}")
        pd.concat(popularity).to_csv(args.out / "figure_inputs/validation_popularity.csv", index=False)
    except (TextPrefBenchError, OSError) as error:
        return failed(error)
    return 0


if __name__ == "__main__":
    sys.exit(main())
