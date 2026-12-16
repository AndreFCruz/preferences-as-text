"""Common CLI helpers and defaults for Amazon Reviews 2023 dataset scripts.

Shared functionality lives in :mod:`utils.commons`, while this module provides
Amazon-specific constants (paths, database sentinels, etc.) and a centralized
:func:`construct_eval_data_split`.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from llms_for_md.eval_data import UserInteractionsEvalDataSplit
from llms_for_md.utils import get_params_with_prefix
from llms_for_md.amazon_data.db import AmazonDB
from llms_for_md.amazon_data.prompts import get_prompt_config_for_category

from . import site_config
from .commons import (
    build_shared_arg_parser,
    DEFAULT_MIN_EVAL_NONREVIEW_RATINGS,
    DEFAULT_MIN_PROFILE_REVIEW_LEN,
    DEFAULT_MIN_PROFILE_REVIEWS,
)

# Amazon-specific defaults
AMAZON_RESULTS_DIR = site_config.results_dir() / "amazon"
AMAZON_USER_PROFILES_DIR = site_config.data_dir() / "amazon" / "user_profiles"
AMAZON_EVAL_POINTS_DIR = site_config.data_dir() / "amazon" / "eval_points"


def parse_db_path(path_str: str) -> Path:
    """Convert the ``--db-path`` CLI argument into a :class:`~pathlib.Path` (site variables are expanded)."""
    return Path(site_config.expand(path_str)).expanduser()


def setup_amazon_arg_parser() -> ArgumentParser:
    """Create a command-line parser for Amazon evaluation scripts.

    Returns
    -------
    argparse.ArgumentParser
    """
    parser = build_shared_arg_parser(
        description="Amazon Reviews 2023 evaluation script",
        parse_db_path=parse_db_path,
        default_results_dir=AMAZON_RESULTS_DIR,
        db_path_help=(
            "Path to the Amazon DuckDB database."
        ),
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filter products by Amazon category (exact match on main_category, case-insensitive)",
    )
    return parser


def construct_eval_data_split(
    *,
    db: AmazonDB | None = None,
    db_path: Path | None = None,
    test_frac: float,
    validation_frac: float,
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    n_train_users: int | None = None,
    n_train_interactions: int | None = None,
    eval_params: dict[str, Any],
    seed: int,
    category: str | None = None,
    verified_purchase_only: bool = True,
) -> UserInteractionsEvalDataSplit:
    """Construct an Amazon evaluation data split.

    Exactly one of ``db`` or ``db_path`` must be provided.

    Parameters
    ----------
    db : AmazonDB, optional
        Pre-initialized Amazon database. Mutually exclusive with ``db_path``.
    db_path : pathlib.Path, optional
        Path to the Amazon DuckDB database. Mutually exclusive with ``db``.
    test_frac : float
        Fraction of users for the test split.
    validation_frac : float
        Fraction of users for the validation split.
    n_test_users : int or None, optional
        Maximum number of test users (capped via ``min(frac_count, n)``).
    n_validation_users : int or None, optional
        Maximum number of validation users (capped via ``min(frac_count, n)``).
    n_train_users : int or None, optional
        Hard cap on the number of training users retained after the
        train/val/test split (subsampled uniformly at random, deterministic
        per ``seed``). When ``None``, all train users are used. Mutually
        exclusive with ``n_train_interactions``.
    n_train_interactions : int or None, optional
        Target number of training interactions. When set, users are
        accumulated in shuffled order (deterministic per ``seed``) until
        the cumulative interaction count crosses the target. Mutually
        exclusive with ``n_train_users``.
    eval_params : dict[str, Any]
        Evaluation parameter overrides.
    seed : int
        Random seed.
    category : str, optional
        Filter by Amazon category (only used when ``db_path`` is provided).
    verified_purchase_only : bool
        Only verified-purchase reviews. Default ``True``.

    Returns
    -------
    UserInteractionsEvalDataSplit
    """
    if db is None and db_path is None:
        raise ValueError("Either 'db' or 'db_path' must be provided")
    if db is not None and db_path is not None:
        raise ValueError("Only one of 'db' or 'db_path' can be provided, not both")

    if db_path is not None:
        db = AmazonDB(
            db_path=db_path,
            category=category,
            verified_purchase_only=verified_purchase_only,
        )
        db.initialize()

    # Copy params and apply Amazon-specific defaults
    eval_params = eval_params.copy()

    # Resolve category-specific prompt style
    prompt_config = get_prompt_config_for_category(category)
    eval_params.setdefault("prompt_style", prompt_config["style"])

    eval_kwargs = get_params_with_prefix(eval_params, "eval")

    eval_data_split = UserInteractionsEvalDataSplit(
        db=db,
        test_frac=test_frac,
        validation_frac=validation_frac,
        n_test_users=n_test_users,
        n_validation_users=n_validation_users,
        n_train_users=n_train_users,
        n_train_interactions=n_train_interactions,
        min_profile_reviews=eval_kwargs.get(
            "min_profile_reviews", DEFAULT_MIN_PROFILE_REVIEWS
        ),
        min_profile_review_len=eval_kwargs.get(
            "min_profile_review_len", DEFAULT_MIN_PROFILE_REVIEW_LEN
        ),
        min_eval_nonreview_ratings=eval_kwargs.get(
            "min_eval_nonreview_ratings", DEFAULT_MIN_EVAL_NONREVIEW_RATINGS
        ),
        prompting_params=eval_params,
        seed=seed,
    )
    return eval_data_split


__all__ = [
    "construct_eval_data_split",
    "parse_db_path",
    "setup_amazon_arg_parser",
    "AMAZON_RESULTS_DIR",
    "AMAZON_USER_PROFILES_DIR",
    "AMAZON_EVAL_POINTS_DIR",
]
