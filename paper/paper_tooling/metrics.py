"""The metrics of the paper: per user (`paper_user_metrics`) and pooled over all candidates (`compute_metrics`).

Per-user metrics are those of `textprefbench.metrics`, with the paper's values for a user without a positive or without
a negative. The paper ranked tied scores in two ways, both of which depend on the row order:

- `numpy-2.3.5-negated` (`compute_per_user_metric_from_df`): the `user_wise_*` metrics of the runs and Figs. 1 and 4.
  Every metric ranks by `argsort_numpy_2_3_5(-score)`.
- `numpy-2.3.5` (`per_user_metric`): the tables and Fig. 5. NDCG ranks by `argsort_numpy_2_3_5(-score)`, precision@k and
  recall@k take `argsort_numpy_2_3_5(score)[-k:]`, and MRR ranks by `argsort_numpy_2_3_5(score)[::-1]`.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
from textprefbench import metrics as tb_metrics
from textprefbench.metrics import TieMode


class MetricNames(NamedTuple):
    label: str    # on plot axes and titles
    slug: str     # in file and folder names
    package: str  # in `textprefbench.metrics`


USER_WISE_METRICS: dict[str, MetricNames] = {
    "user_wise_auc": MetricNames("ROC AUC", "auc", "auc"),
    "user_wise_ndcg_at_10": MetricNames("NDCG@10", "ndcg-at-10", "ndcg@10"),
    "user_wise_mrr": MetricNames("MRR", "mrr", "mrr"),
    "user_wise_recall_at_10": MetricNames("Recall@10", "recall-at-10", "recall@10"),
    "user_wise_precision_at_10": MetricNames("Precision@10", "precision-at-10", "precision@10"),
}
# Metric names of the tables and of Fig. 5 -> names in `textprefbench.metrics`
FIGURE_METRICS = {"roc_auc": "auc", "precision_at_10": "precision@10", "recall_at_10": "recall@10",
                  "mean_reciprocal_rank": "mrr", "ndcg_at_10": "ndcg@10"}


def _degenerate(name: str, labels: np.ndarray, ties: str) -> float:
    """The paper's value of metric `name` for a user whose labels are all 0 or all 1 (the package refuses such
    users): AUC is undefined; without a positive, recall is undefined and the rest 0; without a negative, the
    ranking is perfect."""
    kind, _, k = name.partition("@")
    if kind == "auc" or (kind == "recall" and not labels.any()):
        return float("nan")
    if not labels.any():
        return 0.0
    taken = min(int(k), labels.size) if k else labels.size
    if kind == "precision":
        return taken / int(k) if ties == "numpy-2.3.5-negated" else 1.0
    return taken / labels.size if kind == "recall" else 1.0


def paper_user_metrics(labels: np.ndarray, scores: np.ndarray, metrics: Sequence[str], *,
                       ties: TieMode = "numpy-2.3.5-negated") -> dict[str, float]:
    """`textprefbench.metrics.user_metrics` of one user in a paper tie mode (row order matters), with the paper's
    values for a user without a positive or without a negative (`_degenerate`) and NaN for no candidates."""
    labels = np.asarray(labels, dtype=float)
    if labels.size == 0:
        return dict.fromkeys(metrics, float("nan"))
    if np.isin(labels, (0.0, 1.0)).all() and labels.min() == labels.max():
        return {name: _degenerate(name, labels, ties) for name in metrics}
    return tb_metrics.user_metrics(labels, scores, metrics=metrics, ties=ties)


def compute_per_user_metric_from_df(df: pd.DataFrame, metric: str) -> pd.Series:
    """`metric` (a key of USER_WISE_METRICS) of each user of a predictions frame (columns user_id, label and score),
    users in order of appearance; its mean is the value of the result files."""
    if metric not in USER_WISE_METRICS:
        raise ValueError(f"unsupported metric: {metric!r}")
    name = USER_WISE_METRICS[metric].package

    def one_user(rows: pd.DataFrame) -> float:
        return paper_user_metrics(rows["label"].to_numpy(dtype=float), rows["score"].to_numpy(dtype=float),
                                  (name,))[name]

    return df.groupby("user_id", sort=False)[["label", "score"]].apply(one_user)


def figure_metric(df: pd.DataFrame, metric: str) -> float:
    """`metric` (a key of FIGURE_METRICS) of one user's predictions (columns label and score)."""
    name = FIGURE_METRICS[metric]
    return paper_user_metrics(df["label"].to_numpy(dtype=float), df["score"].to_numpy(dtype=float), (name,),
                              ties="numpy-2.3.5")[name]


def per_user_metric(df: pd.DataFrame, metric: str) -> pd.Series:
    """`figure_metric` of each user of a predictions frame, users in sorted order."""
    return pd.Series({user: figure_metric(rows, metric) for user, rows in df.groupby("user_id")}, name=metric)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, *, precision_at_k: int | None = None) -> dict:
    """The pooled metrics of eval_stats.json: accuracy (argmax of each pair), AUC (scikit-learn on the class-0 column;
    NaN with one class), avg_confidence (mean probability of the true class), cross-entropy (probabilities clipped to
    [1e-15, 1 - 1e-15]) and, with `precision_at_k`, precision_at_<k>: the share of positives among the k highest p
    (ties="numpy-2.3.5").

    `y_true` and `y_pred` have shape (n, 2): [1 - y, y] and [1 - p, p] per row. The values depend on the scale of p (a
    per-user min-max for the popularity and CF models), not only on the ranking."""
    from sklearn.metrics import roc_auc_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_true, axis=1)
    res = {"accuracy": float(np.mean(y_pred_classes == y_true_classes))}
    one_class = np.sum(y_true[:, 0]) in {0, len(y_true)}
    res["auc"] = float("nan") if one_class else float(roc_auc_score(y_true[:, 0], y_pred[:, 0]))
    res["avg_confidence"] = float(np.mean([probs[true] for probs, true in zip(y_pred, y_true_classes)]))
    clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
    res["cross_entropy"] = float(-np.mean(np.sum(y_true * np.log(clipped), axis=1)))
    if precision_at_k is not None:
        name = f"precision@{precision_at_k}"
        res[f"precision_at_{precision_at_k}"] = paper_user_metrics(y_true[:, -1], y_pred[:, -1], (name,),
                                                                   ties="numpy-2.3.5")[name]
    return res
