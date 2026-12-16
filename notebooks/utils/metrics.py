import numpy as np
from sklearn import metrics

from llms_for_md.utils.user_wise_metrics import paper_argsort
# flake8: noqa: E731, C901


def _with_precomputed_fallback(metric_fn, metric_name):
    """Wrap a metric function to check for a pre-computed column first."""
    col = f"_precomputed_{metric_name}"

    def wrapper(df):
        if col in df.columns:
            return df[col].iloc[0]
        return metric_fn(df)

    return wrapper


def get_metric_fn(metric_name):
    if metric_name == "roc_auc":
        metric_fn = lambda df: metrics.roc_auc_score(df['label'], df['score'])
    elif metric_name == "precision":
        metric_fn = lambda df: metrics.precision_score(df['label'], df['class_pred'])
    elif metric_name == "precision_at_10":
        metric_fn = lambda df: precision_at_k(df, k=10)
    elif metric_name == "accuracy":
        metric_fn = lambda df: metrics.accuracy_score(df['label'], df['class_pred'])
    elif metric_name == "balanced_accuracy":
        metric_fn = lambda df: metrics.balanced_accuracy_score(df['label'], df['class_pred'])
    elif metric_name == "recall":
        metric_fn = lambda df: metrics.recall_score(df['label'], df['class_pred'])
    elif metric_name == "recall_at_10":
        metric_fn = lambda df: recall_at_k(df, k=10)
    elif metric_name == "f1":
        metric_fn = lambda df: metrics.f1_score(df['label'], df['class_pred'])
    elif metric_name == "mean_reciprocal_rank":
        metric_fn = lambda df: mean_reciprocal_rank(df)
    elif metric_name == "ece" or metric_name == "expected_calibration_error":
        metric_fn = lambda df: expected_calibration_error(df)
    elif metric_name == "ndcg_at_10":
        metric_fn = lambda df: ndcg_at_k(df, k=10)
    else:
        raise ValueError(f"Invalid metric name: {metric_name}")

    return _with_precomputed_fallback(metric_fn, metric_name)


def precision_at_k(df, k=10):
    """Calculate precision@k metric.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'score' and 'label' columns
    k : int, default=10
        Number of top items to consider

    Returns
    -------
    float
        Precision at k score
    """
    # Get predictions and labels
    scores = df['score'].to_numpy().copy()
    labels = df['label'].to_numpy()

    # Get indices of top k scores
    top_k_indices = paper_argsort(scores)[-k:]

    # Proportion of top k items that are relevant
    return labels[top_k_indices].mean()


def recall_at_k(df, k=10):
    """Calculate recall@k metric.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'score' and 'label' columns
    k : int, default=10
        Number of top items to consider

    Returns
    -------
    float
        Recall at k score
    """
    # Get predictions and labels
    scores = df['score'].to_numpy().copy()
    labels = df['label'].to_numpy()

    # Get indices of top k scores
    top_k_indices = paper_argsort(scores)[-k:]

    # Proportion of relevant items that are retrieved in the top k
    total_relevant_items = labels.sum()
    retrieved_relevant_items = labels[top_k_indices].sum()
    return retrieved_relevant_items / total_relevant_items


def expected_calibration_error(df, n_bins=10):
    """Calculate expected calibration error (ECE).

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'score' and 'label' columns.
    n_bins : int, optional
        Number of bins to partition the predictions. Default is 10.

    Returns
    -------
    float
        The expected calibration error.
    """
    scores = df['score'].to_numpy().copy()
    labels = df['label'].to_numpy()

    # Create bin boundaries from 0 to 1
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower_bound = bin_boundaries[i]
        upper_bound = bin_boundaries[i + 1]
        # Use inclusive upper bound for the last bin
        if i == n_bins - 1:
            mask = (scores >= lower_bound) & (scores <= upper_bound)
        else:
            mask = (scores >= lower_bound) & (scores < upper_bound)

        bin_scores = scores[mask]
        bin_labels = labels[mask]

        if bin_scores.size == 0:
            continue

        avg_confidence = bin_scores.mean()
        accuracy = bin_labels.mean()
        weight = bin_scores.size / scores.size
        ece += weight * abs(avg_confidence - accuracy)

    return ece


def mean_reciprocal_rank(df, query_col=None):
    """Calculate Mean Reciprocal Rank (MRR) metric.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'score' and 'label' columns.
    query_col : str, optional
        Column name representing the query identifier. If provided, the DataFrame
        is grouped by this column and MRR is computed for each query and averaged.
        If None, the DataFrame is treated as a single query.

    Returns
    -------
    float
        Mean Reciprocal Rank score.
    """
    if query_col is not None:
        mrr_list = []
        for _, group in df.groupby(query_col):
            mrr_list.append(mean_reciprocal_rank(group))
        return np.mean(mrr_list)
    else:
        scores = df['score'].to_numpy()
        labels = df['label'].to_numpy()
        return mean_reciprocal_rank_np(labels, scores)


def mean_reciprocal_rank_np(y_true, y_pred):
    """Calculate Mean Reciprocal Rank (MRR) metric.

    Parameters
    ----------
    y_true : numpy.ndarray
        The true labels.
    y_pred : numpy.ndarray
        The predicted scores.

    Returns
    -------
    float
        Mean Reciprocal Rank score.
    """
    sorted_indices = paper_argsort(y_pred)[::-1]
    relevant_ranks = np.where(y_true[sorted_indices] == 1)[0]
    if relevant_ranks.size == 0:
        return 0.0
    return 1.0 / (relevant_ranks[0] + 1)


def ndcg_at_k(df, k=10):
    """
    Calculate Normalized Discounted Cumulative Gain (NDCG) at rank k.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'score' and 'label' columns.
    k : int, optional
        Rank cutoff at which to calculate NDCG. Default is 10.

    Returns
    -------
    float
        The computed NDCG at rank k.
    """
    scores = df['score'].to_numpy().copy()
    labels = df['label'].to_numpy()

    # Sort indices by predicted score in descending order
    order = paper_argsort(-scores)
    ranked_labels = labels[order][:k]

    # Calculate Discounted Cumulative Gain (DCG)
    discounts = np.log2(np.arange(1, ranked_labels.size + 1) + 1)
    dcg = np.sum((2 ** ranked_labels - 1) / discounts)

    # Compute Ideal DCG (IDCG) using true labels sorted in descending order
    ideal_order = np.argsort(-labels)
    ideal_labels = labels[ideal_order][:k]
    idcg = np.sum((2 ** ideal_labels - 1) / discounts)

    return dcg / idcg if idcg > 0 else 0.0
