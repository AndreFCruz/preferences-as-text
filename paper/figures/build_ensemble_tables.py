"""Build the paper's two results tables (Table 1 and the full appendix table) from selected test predictions.

    python paper/figures/build_ensemble_tables.py --results-root <results dir> --output-dir <table dir>

Each file contains the tabular environment. Captions and labels are in the manuscript.
"""
from __future__ import annotations

import argparse
import json
from collections import namedtuple
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from paper_tooling import plotting
from paper_tooling.metrics import per_user_metric
from paper_tooling.pipeline import site_config
from paper_tooling.results import find_predictions_csv, selected_models_dirname

# (metric of the figures, header). No Precision@10: with exactly 10 positives among each user's 50 candidates it equals
# Recall@10.
METRICS = [("ndcg_at_10", "NDCG"), ("mean_reciprocal_rank", "MRR"), ("roc_auc", "AUC"), ("recall_at_10", "R@10")]
# Selection folders (summarize_best_results.py); every row but the 100K CF ones takes the one at 1M interactions.
VARIANT = "all-selected-models-cf-train-interactions-{cap}"

# The CF rows: tuned = the selected configuration at the cap; default = the test run at the cap with the
# hyperparameters of implicit (https://benfred.github.io/implicit/).
CF = namedtuple("CF", ["cap", "n_interactions", "setting"])
CF_ROWS = [CF("1M", 1_000_000, "tuned"), CF("1M", 1_000_000, "default"),
           CF("100K", 100_000, "tuned"), CF("100K", 100_000, "default")]
DEFAULT_CF_HP = {"factors": 100, "regularization": 0.01, "alpha": 1.0, "iterations": 15}

# Rows of Table 1, top to bottom, and the ensembles above them in the full table.
BASE_ROWS = ["Text", "Categorical", *CF_ROWS, "Popularity"]
ENSEMBLE_ROWS = ["Text + Interactions + Categorical", "Interactions + Categorical", "Text + Categorical",
                 "Text + Interactions"]

Row = str | CF
Cell = tuple[Row, str, str]  # row, dataset key, metric


def _default_cf_predictions(test_dir: Path, n_interactions: int) -> pd.DataFrame | None:
    """Predictions of the latest CF run in `test_dir` with this train cap and the default hyperparameters."""
    for path in sorted(test_dir.glob("*/*collaborative_filtering*eval_stats.json"), reverse=True):
        run = json.loads(path.read_text())
        kwargs = run["classifier_details"]["model_kwargs"]
        if (run["data_details"].get("n_train_interactions") == n_interactions
                and all(kwargs.get(name) == value for name, value in DEFAULT_CF_HP.items())):
            csv = find_predictions_csv(path)
            return None if csv is None else pd.read_csv(csv, index_col=False)
    return None


def _row_predictions(test_dir: Path, selection_metric: str) -> dict[Row, pd.DataFrame | None]:
    """The predictions of each row of the full table for one dataset (None: missing)."""
    at_cap = {cap: plotting.load_predictions(
        test_dir / selected_models_dirname(VARIANT.format(cap=cap), selection_metric), selection_metric)
        for cap in ("1M", "100K")}
    rows: dict[Row, pd.DataFrame | None] = {}
    for row in [*ENSEMBLE_ROWS, *BASE_ROWS]:
        if isinstance(row, str):
            rows[row] = at_cap["1M"].get(row)
        elif row.setting == "tuned":
            rows[row] = at_cap[row.cap].get("Interactions")
        else:
            rows[row] = _default_cf_predictions(test_dir, row.n_interactions)
    return rows


def _user_scores(results_root: Path, selection_metric: str) -> dict[tuple[str, str], pd.DataFrame]:
    """(dataset key, metric) -> per-user scores (index user_id, one column per row with predictions)."""
    scores = {}
    for dataset, (folder, _) in plotting.DATASETS.items():
        print(f"Scoring {dataset}", flush=True)
        predictions = _row_predictions(results_root / folder / "test", selection_metric)
        if missing := [row for row, frame in predictions.items() if frame is None]:
            print(f"  [{dataset}] skipping missing rows: {missing}")
        for metric, _ in METRICS:
            columns = {row: per_user_metric(frame, metric) for row, frame in predictions.items() if frame is not None}
            table = pd.concat(columns.values(), axis=1)
            table.columns = pd.Index(list(columns), tupleize_cols=False)
            scores[dataset, metric] = table
    return scores


def _best_and_ties(scores: pd.DataFrame, alpha: float) -> set[Row]:
    """The column with the best mean and those a paired Wilcoxon test does not tell from it (p > alpha)."""
    best = scores[scores.mean().idxmax()]
    return {row for row in scores
            if (scores[row] == best).all() or stats.wilcoxon(best, scores[row])[1] > alpha}


def _summarize(scores: Mapping[tuple[str, str], pd.DataFrame], rows: Sequence[Row], alpha: float,
               ) -> tuple[dict[Cell, float], set[Cell], set[Cell]]:
    """(means, bold cells, underlined cells) of a table with `rows`, over the users that all its rows share. Bold: the
    best row and its ties; underlined: the same among the base rows."""
    means, bold, underline = {}, set(), set()
    for (dataset, metric), frame in scores.items():
        frame = frame[[row for row in rows if row in frame.columns]].dropna()
        means.update({(row, dataset, metric): value for row, value in frame.mean().items()})
        bold |= {(row, dataset, metric) for row in _best_and_ties(frame, alpha)}
        base = frame[[row for row in BASE_ROWS if row in frame.columns]]
        underline |= {(row, dataset, metric) for row in _best_and_ties(base, alpha)}
    return means, bold, underline


def _row_label(row: Row, combined: bool) -> str:
    """The model and setting columns of the two published tables."""
    if isinstance(row, CF):
        model = "Interactions (CF)" if row == CF_ROWS[0] else ""
        return rf"{model} & \textit{{{row.cap}, {row.setting}}}"
    if row == "Text":
        return "Text (LLM) &" if combined else r"Text & \textit{free-form (ZS LLM)}"
    if row == "Categorical":
        return r"Categorical \textit{from Text} (MLP) &" if combined else r" & \textit{categorical (MLP)}"
    if row == "Popularity":
        return "Popularity &"
    return rf"\multicolumn{{2}}{{l}}{{{row}}}"


def _render_table(scores: Mapping[tuple[str, str], pd.DataFrame], rows: Sequence[Row], alpha: float) -> str:
    """A booktabs ``tabular``: Amazon above Goodreads, a line per entry of `rows`. With ensembles, a midrule below them
    and the best base models underlined where not bold."""
    combined = ENSEMBLE_ROWS[0] in rows
    means, bold, underline = _summarize(scores, rows, alpha)

    def cell(key: Cell) -> str:
        if np.isnan(value := means.get(key, float("nan"))):
            return "--"
        if key in bold:
            return rf"\textbf{{{value:.3f}}}"
        return rf"\underline{{{value:.3f}}}" if combined and key in underline else f"{value:.3f}"

    n = len(METRICS)
    lines = [r"\begin{tabular}{ll" + "c" * 3 * n + "}", r"\toprule"]
    datasets = list(plotting.DATASETS)
    for block in (datasets[:3], datasets[3:]):
        labels = [plotting.DATASETS[dataset][1].replace("&", r"\&") for dataset in block]
        lines += [" & ".join([r"\multicolumn{2}{l}{\multirow{2}{*}{Preference representation (model)}}",
                              *(rf"\multicolumn{{{n}}}{{c}}{{{label}}}" for label in labels)]) + r" \\",
                  " ".join(rf"\cmidrule(lr){{{3 + k * n}-{2 + (k + 1) * n}}}" for k in range(3)),
                  " & ".join([" &", *(header for _ in block for _, header in METRICS)]) + r" \\",
                  r"\midrule"]
        for row in rows:
            if row in (CF_ROWS[0], "Popularity"):
                lines.append(r"\addlinespace[2pt]")
            cells = [cell((row, dataset, metric)) for dataset in block for metric, _ in METRICS]
            lines.append(" & ".join([_row_label(row, combined), *cells]) + r" \\")
            if row == ENSEMBLE_ROWS[-1]:
                lines.append(r"\midrule")
        lines.append(r"\midrule" if block[0] == datasets[0] else r"\bottomrule")
    return "\n".join([*lines, r"\end{tabular}", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection-metric", default="user_wise_ndcg_at_10",
                        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
                        help="metric of the selection folders (default: the paper's, user_wise_ndcg_at_10)")
    parser.add_argument("--alpha", type=float, default=0.05, help="paired Wilcoxon threshold for ties (default 0.05)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--results-root", type=Path, default=None, help="default: the repository's results/")
    args = parser.parse_args()

    scores = _user_scores(args.results_root or site_config.results_dir(), args.selection_metric)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("table_base_models_cf-variants.tex", BASE_ROWS),
                       ("table_all_models_cf-variants.tex", [*ENSEMBLE_ROWS, *BASE_ROWS])):
        path = args.output_dir / name
        path.write_text(_render_table(scores, rows, args.alpha))
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
