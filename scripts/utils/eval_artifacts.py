"""Shared helpers to persist evaluation artifacts of the evaluation scripts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from llms_for_md.classifiers import LLMClassifier
from llms_for_md.eval_data import EvalDataSplit, LLMEvalPoint, UserInteractionsEvalPoint
from llms_for_md.metrics import compute_metrics


def save_user_interactions_eval_artifacts(
    *,
    user_eval_points: Sequence[UserInteractionsEvalPoint],
    predictions: Sequence[np.ndarray],
    classifier: Any,
    eval_data_split: EvalDataSplit,
    results_dir: Path,
    results_file_prefix: str,
    eval_split: str,
    eval_points_path: Path | None,
    user_profiles_path: Path | None,
    extra_eval_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten per-user predictions, compute metrics, and save interaction artifacts.

    Parameters
    ----------
    user_eval_points : Sequence[UserInteractionsEvalPoint]
        Evaluation objects containing per-user recommendation candidates.
    predictions : Sequence[numpy.ndarray]
        Probability arrays aligned with ``user_eval_points``. Arrays may be 1-D (positive class only)
        or 2-D (explicit positive/negative probabilities).
    classifier : Any
        Classifier or recommender used to produce ``predictions``. Expected to expose ``details``.
        API-backed LLM classifiers (subclasses of
        :class:`llms_for_md.classifiers.LLMClassifier`) additionally expose
        ``history`` and ``api_client``: for them the API stats and the request
        history are written too.
    eval_data_split : EvalDataSplit
        Evaluation data split used to generate ``user_eval_points``.
    results_dir : pathlib.Path
        Directory where log artifacts should be written.
    results_file_prefix : str
        Prefix applied to artifact filenames.
    eval_split : {"test", "validation"}
        Dataset split used to build the evaluation points. Stored for bookkeeping.
    eval_points_path : pathlib.Path or None
        Optional on-disk location of serialized evaluation points.
    user_profiles_path : pathlib.Path or None
        Optional path to the serialized user profiles file.
    extra_eval_stats : dict or None, optional
        Top-level keys appended to the eval stats (e.g. ``eval_points``: the provenance of the scored eval-points
        file). They must not collide with the standard keys. Default None: eval stats unchanged.

    Returns
    -------
    dict[str, Any]
        Dictionary containing evaluation metrics, metadata, and artifact locations.
    """
    flat_samples: list[LLMEvalPoint] = []
    flat_preds_list: list[np.ndarray] = []
    for user_pts, preds in zip(user_eval_points, predictions):
        item_pts = user_pts.construct_item_wise_eval_points()
        flat_samples.extend(item_pts)
        if preds.ndim == 1:
            preds = np.stack([1 - preds, preds], axis=1)
        flat_preds_list.append(preds)

    flat_preds = np.vstack(flat_preds_list) if flat_preds_list else np.empty((0, 2), dtype=np.float32)
    flat_labels = (
        np.vstack([[1 - sample.get_y(), sample.get_y()] for sample in flat_samples])
        if flat_samples
        else np.empty((0, 2), dtype=np.int64)
    )

    valid_mask = ~np.isnan(flat_preds).any(axis=1)
    n_invalid = int(np.sum(~valid_mask))
    if n_invalid > 0:
        logging.error("Filtered out %d sample(s) with NaN predictions", n_invalid)
        flat_preds = flat_preds[valid_mask]
        flat_labels = flat_labels[valid_mask]
        flat_samples = [sample for idx, sample in enumerate(flat_samples) if valid_mask[idx]]

    eval_metrics = compute_metrics(y_true=flat_labels, y_pred=flat_preds)
    user_wise_metrics: list[dict[str, float]] = [
        compute_metrics(
            y_true=np.vstack([[1 - pt.get_y(), pt.get_y()] for pt in user_pt.construct_item_wise_eval_points()]),
            y_pred=np.stack([1 - pred, pred], axis=1) if pred.ndim == 1 else pred,
            precision_at_k=10,
        )
        for user_pt, pred in zip(user_eval_points, predictions)
    ]
    for metric_name in ["precision_at_10", "accuracy", "auc"]:
        eval_metrics[f"user_wise_{metric_name}"] = float(np.mean([m[metric_name] for m in user_wise_metrics]))

    eval_stats = {
        "eval_metrics": eval_metrics,
        "user_wise_metrics": user_wise_metrics,
        "user_num_profile_interactions": [pt.num_profile_interactions for pt in user_eval_points],
        "classifier_details": classifier.details,
        "data_details": {
            "n_eval_samples": len(flat_samples),
            "n_invalid_eval_samples": n_invalid,
            **eval_data_split.details,
            **eval_data_split.db.details,
        },
        "results_dir": results_dir.as_posix(),
        "results_file_prefix": results_file_prefix,
        "eval_split": eval_split,
        "eval_points_path": eval_points_path.as_posix() if eval_points_path else None,
        "user_profiles_path": user_profiles_path.as_posix() if user_profiles_path else None,
    }
    for key, value in (extra_eval_stats or {}).items():
        if key in eval_stats:
            raise ValueError(f"extra_eval_stats key {key!r} collides with a standard eval-stats key")
        eval_stats[key] = value

    if isinstance(classifier, LLMClassifier):
        eval_stats["api_stats"] = classifier.get_api_client().details
        history_file = results_dir / f"{results_file_prefix}_api_request_history.json"
        eval_stats["api_history_path"] = history_file.as_posix()
        with open(history_file, "w", encoding="utf-8") as file:
            json.dump(classifier.history, file, indent=4)

    def _sample_row(sample: LLMEvalPoint, pred: np.ndarray, label: np.ndarray) -> dict[str, Any]:
        return {
            "class_label": int(np.argmax(label)),
            "class_pred": int(np.argmax(pred)),
            "score": float(pred[1]) if len(pred) > 1 else float(pred),
            "confidence": float(pred[int(np.argmax(label))]),
            **sample.details,
        }

    preds_df = pd.DataFrame(
        [_sample_row(sample, pred, label) for sample, pred, label in zip(flat_samples, flat_preds, flat_labels)]
    )
    preds_path = results_dir / f"{results_file_prefix}_predictions.csv"
    preds_df.to_csv(preds_path, index=False)
    eval_stats["predictions_path"] = preds_path.as_posix()

    stats_file = results_dir / f"{results_file_prefix}_eval_stats.json"
    eval_stats["eval_stats_path"] = stats_file.as_posix()
    with open(stats_file, "w", encoding="utf-8") as file:
        json.dump(eval_stats, file, indent=4)

    logging.info("Saved evaluation stats to `%s`", stats_file.as_posix())
    print(f"Saved evaluation stats to `{stats_file.as_posix()}`")

    return eval_stats
