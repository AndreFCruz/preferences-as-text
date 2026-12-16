from __future__ import annotations

import numpy as np
import pytest

from llms_for_md.metrics import compute_metrics


def test_compute_metrics_handles_precision_at_k_and_auc_nan() -> None:
    y_true = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.float32)
    y_pred = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9]], dtype=np.float32)

    metrics = compute_metrics(y_true, y_pred, precision_at_k=2)

    assert np.isnan(metrics["auc"])
    assert metrics["accuracy"] == pytest.approx(2 / 3)

    top_two_indices = np.argsort(y_pred[:, -1])[-2:]
    expected_precision = np.mean(y_true[top_two_indices, -1])
    assert metrics["precision_at_2"] == expected_precision


def test_compute_metrics_clips_probabilities_for_cross_entropy() -> None:
    y_true = np.array([[1, 0], [0, 1]], dtype=np.float32)
    y_pred = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    metrics = compute_metrics(y_true, y_pred)

    epsilon = 1e-15
    clipped = np.clip(y_pred, epsilon, 1 - epsilon)
    expected_ce = -np.mean(np.sum(y_true * np.log(clipped), axis=1))

    assert metrics["cross_entropy"] == pytest.approx(expected_ce)
    assert metrics["avg_confidence"] == pytest.approx(1.0)
