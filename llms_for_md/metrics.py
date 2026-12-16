"""Helper functions for computing performance metrics.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from llms_for_md.utils.user_wise_metrics import paper_argsort


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    precision_at_k: int = None,
) -> dict:
    """Evaluate predictions and return performance metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels, shape (n_samples, n_classes)
    y_pred : np.ndarray
        Predicted probabilities, shape (n_samples, n_classes)
    precision_at_k : int, optional
        If specified, compute precision at k

    Returns
    -------
    dict
        Dictionary containing various performance metrics:
        - accuracy: Proportion of correct predictions
        - auc: Area under the ROC curve
        - avg_confidence: Mean predicted probability for correct class
        - cross_entropy: Cross-entropy loss
        - precision_at_k: Precision at k (correctly predicted positive items in top k)
    """
    # Convert probabilities to class predictions
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_true, axis=1)

    # Compute precision at k
    y_pred_binary = y_pred[:, -1] if y_pred.shape[1] > 1 else y_pred
    y_true_binary = y_true[:, -1] if y_true.shape[1] > 1 else y_true
    precision_at_k_value = None
    if precision_at_k is not None:
        # Indices of k samples with highest predicted probability
        top_k_scores_indices = paper_argsort(y_pred_binary)[-precision_at_k:]

        # Compute precision at k
        precision_at_k_value = np.mean(y_true_binary[top_k_scores_indices])

    # Calculate accuracy
    accuracy = np.mean(y_pred_classes == y_true_classes)

    # Calculate AUC (using positive class probabilities)
    if np.sum(y_true[:, 0]) in {0, len(y_true)}:
        auc = float("nan")
    else:
        auc = roc_auc_score(y_true[:, 0], y_pred[:, 0])

    # Calculate average confidence for correct predictions
    avg_confidence = np.mean([
        pred_probs[true_class]
        for pred_probs, true_class in zip(y_pred, y_true_classes)
    ])

    # Calculate cross-entropy loss
    epsilon = 1e-15  # Small constant to avoid log(0)
    y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
    cross_entropy = -np.mean(
        np.sum(y_true * np.log(y_pred_clipped), axis=1)
    )

    res = {
        "accuracy": float(accuracy),
        "auc": float(auc),
        "avg_confidence": float(avg_confidence),
        "cross_entropy": float(cross_entropy),
    }

    if precision_at_k is not None:
        res[f"precision_at_{precision_at_k}"] = float(precision_at_k_value)

    return res
