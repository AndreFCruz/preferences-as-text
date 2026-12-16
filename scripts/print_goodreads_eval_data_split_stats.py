#!/usr/bin/env python3
"""Print summary statistics for a Goodreads evaluation data split."""
from __future__ import annotations

import json
import logging
import warnings
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from llms_for_md.eval_data import UserInteractionsEvalDataSplit
from llms_for_md.goodreads_data.db import GoodreadsDB
from llms_for_md.utils import get_params_with_prefix

from utils.commons import (
    DEFAULT_MIN_EVAL_NONREVIEW_RATINGS,
    DEFAULT_MIN_PROFILE_REVIEW_LEN,
    DEFAULT_MIN_PROFILE_REVIEWS,
    maybe_copy_db_to_tmp,
    write_appendix_statistics,
)
from utils.commons_goodreads import (
    GOODREADS_EVAL_POINTS_DIR,
    GOODREADS_USER_PROFILES_DIR,
    setup_goodreads_arg_parser,
)
from utils.user_profile_generation import maybe_subsample_users


def build_arg_parser() -> ArgumentParser:
    """Build the CLI argument parser for evaluation split stats.

    Returns
    -------
    argparse.ArgumentParser
        Parser instance with Goodreads split arguments.
    """
    parser = setup_goodreads_arg_parser()
    parser.description = "Print Goodreads eval split summary statistics"

    parser.add_argument(
        "--user-profiles-dir",
        type=Path,
        help=f"Path to the directory to save user profiles (default: {GOODREADS_USER_PROFILES_DIR})",
        default=GOODREADS_USER_PROFILES_DIR,
    )
    parser.add_argument(
        "--n-eval-users",
        type=int,
        default=None,
        help="Number of user evaluation points to sample (default: all)",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        choices=["test", "validation"],
        default="test",
        help="Which split's users to use for profiles/eval generation (default: test)",
    )
    parser.add_argument(
        "--eval-points-dir",
        type=Path,
        default=GOODREADS_EVAL_POINTS_DIR,
        help=(
            "Directory where evaluation points should be stored when generated "
            f"(default: {GOODREADS_EVAL_POINTS_DIR.as_posix()})"
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO)",
    )
    parser.add_argument(
        "--appendix-stats",
        action="store_true",
        help=(
            "Also compute detailed per-representation distributions (review "
            "lengths, per-user/-item degrees, profile/eval breakdowns) and "
            "write them to <results-dir>/appendix_stats.json (default: False)."
        ),
    )
    parser.add_argument(
        "--appendix-include-dataset",
        action="store_true",
        help=(
            "When --appendix-stats is set, also compute the (expensive) "
            "full-database distributions (default: False)."
        ),
    )
    return parser


def construct_eval_data_split(
    *,
    db_path: Path,
    users_table: str,
    interactions_table: str,
    books_table: str,
    authors_table: str,
    test_frac: float,
    validation_frac: float,
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    n_train_users: int | None = None,
    n_train_interactions: int | None = None,
    eval_params: dict[str, Any],
    seed: int,
) -> UserInteractionsEvalDataSplit:
    """Construct an evaluation data split for Goodreads.

    Parameters
    ----------
    db_path : Path
        Path to the Goodreads SQLite database.
    users_table : str
        Name of the users table.
    interactions_table : str
        Name of the interactions table.
    books_table : str
        Name of the books table.
    authors_table : str
        Name of the authors table.
    test_frac : float
        Fraction of users to include in the test split.
    validation_frac : float
        Fraction of users to include in the validation split.
    n_test_users : int or None, optional
        Maximum number of test users (capped via ``min(frac_count, n)``).
    n_validation_users : int or None, optional
        Maximum number of validation users (capped via ``min(frac_count, n)``).
    n_train_users : int or None, optional
        Hard cap on the number of training users retained after the
        train/val/test split (subsampled uniformly at random, deterministic
        per ``seed``). Mutually exclusive with ``n_train_interactions``.
    n_train_interactions : int or None, optional
        Target number of training interactions. When set, train users are
        accumulated in shuffled order (deterministic per ``seed``) until the
        cumulative interaction count crosses the target. This mirrors the CF
        training data path. Mutually exclusive with ``n_train_users``.
    eval_params : dict[str, Any]
        Extra evaluation parameters forwarded to the split.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    UserInteractionsEvalDataSplit
        Initialized evaluation data split instance.
    """
    eval_params = eval_params.copy()
    eval_params.setdefault("prompt_style", "book")

    db = GoodreadsDB(
        db_path=db_path,
        users_table=users_table,
        interactions_table=interactions_table,
        books_table=books_table,
        authors_table=authors_table,
    )
    db.initialize()

    eval_kwargs = get_params_with_prefix(eval_params, "eval")
    eval_data_split = UserInteractionsEvalDataSplit(
        db=db,
        test_frac=test_frac,
        validation_frac=validation_frac,
        n_test_users=n_test_users,
        n_validation_users=n_validation_users,
        n_train_users=n_train_users,
        n_train_interactions=n_train_interactions,
        min_profile_reviews=eval_kwargs.get("min_profile_reviews", DEFAULT_MIN_PROFILE_REVIEWS),
        min_profile_review_len=eval_kwargs.get("min_profile_review_len", DEFAULT_MIN_PROFILE_REVIEW_LEN),
        min_eval_nonreview_ratings=eval_kwargs.get(
            "min_eval_nonreview_ratings", DEFAULT_MIN_EVAL_NONREVIEW_RATINGS
        ),
        prompting_params=eval_params,
        seed=seed,
    )
    return eval_data_split


def collect_user_stats(
    users: list[Any],
    *,
    min_profile_review_len: int,
) -> dict[str, int]:
    """Collect summary statistics for a user collection.

    Parameters
    ----------
    users : list[Any]
        User objects with interactions and items.
    min_profile_review_len : int
        Minimum review length used to define profile interactions.

    Returns
    -------
    dict[str, int]
        Dictionary of interaction and review counts for the users.
    """
    item_ids: set[str] = set()
    total_interactions = 0
    profile_interactions = 0
    total_reviews = 0
    profile_reviews = 0

    for user in users:
        for interaction in user.get_interactions_sorted():
            total_interactions += 1
            item_id = interaction.get_item_id()
            if item_id is not None:
                item_ids.add(item_id)

            review_text = interaction.get_review_text()
            if review_text is not None:
                total_reviews += 1
                if len(review_text) >= min_profile_review_len:
                    profile_reviews += 1
                    profile_interactions += 1

    eval_interactions = total_interactions - profile_interactions

    return {
        "users": len(users),
        "items": len(item_ids),
        "interactions_profile": profile_interactions,
        "interactions_eval": eval_interactions,
        "interactions_total": total_interactions,
        "reviews_profile": profile_reviews,
        "reviews_total": total_reviews,
    }


def main() -> None:
    """Run the Goodreads eval split summary script."""
    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level))

    ignored_args: dict[str, Any] = {
        "model_name": args.model_name,
        "results_dir": args.results_dir,
        "batch_size": args.batch_size,
        "models_dir": args.models_dir,
        "cache_dir": args.cache_dir,
        "user_profiles_dir": args.user_profiles_dir,
        "eval_split": args.eval_split,
        "eval_points_dir": args.eval_points_dir,
    }
    if args.n_eval_users is None:
        ignored_args["n_eval_users"] = args.n_eval_users
    logging.info(
        "Ignoring CLI arguments not used for split stats: %s",
        ", ".join(f"{key}={value!r}" for key, value in ignored_args.items()),
    )

    if args.eval_param:
        logging.info("Evaluation parameters: %s", args.eval_param)

    args.db_path = maybe_copy_db_to_tmp(args.db_path, use_tmp_dir=args.use_tmp_dir)

    if args.n_eval_users is not None:
        warnings.warn(
            "--n-eval-users sub-samples the evaluation users after the split is built. "
            "To cap the split itself, use --n-test-users / --n-validation-users.",
            UserWarning,
            stacklevel=2,
        )

    eval_data_split = construct_eval_data_split(
        db_path=args.db_path,
        users_table=args.users_table,
        interactions_table=args.interactions_table,
        books_table=args.books_table,
        authors_table=args.authors_table,
        test_frac=args.test_frac,
        validation_frac=args.validation_frac,
        n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users,
        n_train_users=args.n_train_users,
        n_train_interactions=args.n_train_interactions,
        eval_params=args.eval_param,
        seed=args.seed,
    )

    eval_data_split.initialize_users_split()
    summary = eval_data_split.get_eval_data_split_summary()

    if args.n_eval_users is not None:
        subsample_summary: dict[str, Any] = {
            "requested_n_eval_users": args.n_eval_users,
        }
        for split_name, eval_users, profile_users in (
            ("test", eval_data_split.test_users, eval_data_split.test_users_profile_data),
            ("validation", eval_data_split.val_users, eval_data_split.val_users_profile_data),
        ):
            sampled_profile_users = maybe_subsample_users(profile_users, args.n_eval_users, args.seed)
            sampled_user_ids = {user.get_user_id() for user in sampled_profile_users}
            sampled_eval_users = [user for user in eval_users if user.get_user_id() in sampled_user_ids]
            subsample_summary[split_name] = {
                "users_sampled": len(sampled_eval_users),
                "stats": collect_user_stats(
                    sampled_eval_users,
                    min_profile_review_len=eval_data_split._min_profile_review_len,
                ),
            }

        summary["eval_split_subsample"] = subsample_summary

    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.appendix_stats:
        write_appendix_statistics(
            eval_data_split,
            results_dir=args.results_dir,
            basic_summary=summary,
            include_dataset=args.appendix_include_dataset,
        )


if __name__ == "__main__":
    main()
