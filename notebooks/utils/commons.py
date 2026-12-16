"""Utility functions for notebooks.
"""
import re
from typing import Callable

import numpy as np
from tqdm import tqdm


def sanitize_name(name: str, *, omit_org: bool = False) -> str:
    """Sanitize a name for use in a filename."""
    if omit_org:
        if "/" in name:
            name = name.split("/")[-1]
        if "--" in name:
            name = name.split("--")[-1]

    name = re.sub("[_]", "-", name)
    name = re.sub(r"[^a-zA-Z0-9-]", "_", name.lower())
    return name


def get_pretty_model_name(model_name: str) -> str:
    """Get a prettified model name from a given model identifier.
    """
    # Remove parenthesis
    model_name = re.sub(r'[\(\)]', '', model_name).strip()
    if "/" in model_name:
        model_name = model_name.split("/")[-1]
    if "gpt" in model_name:
        model_name = model_name.replace("gpt", "GPT")
    if "gemini" in model_name:
        model_name = model_name.replace("gemini", "Gemini")
    if "llama" in model_name:
        model_name = model_name.replace("llama", "Llama")

    return model_name


def bootstrap_metrics(
    metric_fns: dict[str, Callable],
    y_true: np.ndarray,
    y_pred_scores: np.ndarray,
    n_bootstraps: int = 1000,
    confidence_pct: float = 95,
    seed: int = 42,
    show_pbar: bool = True,
) -> dict[str, float]:
    """Computes bootstrap estimates of the given metrics on the given data.

    Parameters
    ----------
    metric_fns : dict[str, Callable]
        The dictionary of metric names to callable metric functions, for which
        bootstrap estimates will be computed. Each function should take two
        arguments, respectively `y_true` and `y_pred_scores`, and return a float.
    y_true : np.ndarray
        The true labels.
    y_pred_scores : np.ndarray
        The score predictions.
    n_bootstraps : int, optional
        The number of bootstrap samples to draw, by default 1000.
    confidence_pct : float, optional
        The confidence percentage to use for the bootstrap estimates, by default
        95 (i.e., 2.5 to 97.5 percentile of results).
    seed : int, optional
        The random seed, by default 42.

    Returns
    -------
    aggregated_results : dict[str, float]
        The bootstrap mean, standard deviation, and confidence percentiles of
        the metric(s) provided in `metric_fns`.
    """
    assert len(y_true) == len(y_pred_scores)
    rng = np.random.default_rng(seed=seed)

    # Draw k bootstrap samples WITH replacement
    results = []
    for _ in tqdm(range(n_bootstraps), disable=not show_pbar):
        # Indices of current bootstrap sample
        indices = rng.choice(len(y_true), replace=True, size=len(y_true))
        y_true_bootstrap = y_true[indices]
        y_pred_scores_bootstrap = y_pred_scores[indices]

        # Evaluate predictions on this bootstrap sample
        results.append({
            metric_name: metric(y_true_bootstrap, y_pred_scores_bootstrap)
            for metric_name, metric in metric_fns.items()
        })

    # Aggregate results at the percentiles given by confidence_pct
    aggregated_results = {}
    low_percentile = (100 - confidence_pct) / 2
    confidence_percentiles = [low_percentile, 100 - low_percentile]

    for metric_name in metric_fns:
        metric_values = np.array([r[metric_name] for r in results])
        percentiles = tuple(np.percentile(metric_values, confidence_percentiles))

        aggregated_results[f"{metric_name}_mean"] = np.mean(metric_values)
        aggregated_results[f"{metric_name}_stdev"] = np.std(metric_values)
        aggregated_results[f"{metric_name}_low-percentile"] = percentiles[0]
        aggregated_results[f"{metric_name}_high-percentile"] = percentiles[1]

    return aggregated_results


def find_dict_differences(d1: dict, d2: dict) -> dict:
    """Find all fields in d1 that are different from d2.
    Will recursively handle nested dictionaries.

    Returns
    -------
    d1_diff_dict : dict
        Dictionary containing all elements of d1 that are different from d2.
    """
    d1_diff_dict = {}
    for key, value in d1.items():
        if key not in d2:
            d1_diff_dict[key] = value
        elif isinstance(value, dict):
            d1_diff_dict[key] = find_dict_differences(value, d2[key])
        elif value != d2[key]:
            d1_diff_dict[key] = value

    return d1_diff_dict


def flatten_dict(nested_dict, parent_key='', sep='.'):
    """Flatten a nested dictionary into a single-level dictionary.

    Parameters
    ----------
    nested_dict : dict
        Dictionary with nested structure to flatten
    parent_key : str, optional
        Key from parent level, by default ''
    sep : str, optional
        Separator for nested keys, by default '.'

    Returns
    -------
    dict
        Flattened dictionary with no nested structures
    """
    flat_dict = {}
    for key, value in nested_dict.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key

        if isinstance(value, dict):
            # Recursively flatten nested dictionaries
            flat_dict.update(flatten_dict(value, new_key, sep))
        else:
            # Add the leaf values to the result
            flat_dict[new_key] = value

    return flat_dict


def rgb_to_cmy(rgb):
    """Convert RGB to CMY."""
    return 1 - np.array(rgb)


def cmy_to_rgb(cmy):
    """Convert CMY to RGB."""
    return 1 - np.array(cmy)


def subtractive_mix(rgb1, rgb2):
    """Mix two RGB colors subtractive-style."""
    cmy1 = rgb_to_cmy(rgb1)
    cmy2 = rgb_to_cmy(rgb2)
    mixed_cmy = np.maximum(cmy1, cmy2)  # subtractive = more ink = max
    return tuple(cmy_to_rgb(mixed_cmy))
