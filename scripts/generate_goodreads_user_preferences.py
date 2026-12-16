#!/usr/bin/env python3
"""Runnable module to create user preference profiles for Goodreads data.
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from llms_for_md.utils import setup_log_file, get_params_with_prefix
from llms_for_md.goodreads_data.db import GoodreadsDB
from llms_for_md.classifiers.llm import GoodReadsUserProfileLLMGenerator
from llms_for_md.eval_data import UserInteractionsEvalDataSplit
from llms_for_md.goodreads_data.user import User, UserType

from utils.commons import (
    get_results_file_prefix,
    maybe_copy_db_to_tmp,
    resolve_baseline_classifier,
    DEFAULT_MIN_PROFILE_REVIEWS,
    DEFAULT_MIN_PROFILE_REVIEW_LEN,
    DEFAULT_MIN_EVAL_NONREVIEW_RATINGS,
)
from utils.commons_goodreads import (
    setup_goodreads_arg_parser,
    GOODREADS_USER_PROFILES_DIR,
    GOODREADS_EVAL_POINTS_DIR,
)
from utils.serialized_user_profiles import SerializedUserProfiles
from utils.user_profile_generation import (
    generate_eval_points_if_requested,
    maybe_subsample_users,
)


def construct_eval_data_split(
    *,
    db_path: Path,
    users_table: str,
    interactions_table: str,
    books_table: str,
    authors_table: str,
    test_frac: float,
    validation_frac: float = 0.01,
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    n_train_users: int | None = None,
    n_train_interactions: int | None = None,
    eval_params: dict[str, Any],
    seed: int,
) -> UserInteractionsEvalDataSplit:
    """Construct an evaluation data generator."""
    # Copy params so we can apply Goodreads-specific defaults without mutating callers.
    eval_params = eval_params.copy()

    # Goodreads uses books; default prompt wording should reflect that.
    # Users can override via `--eval-param prompt_style=<...>`.
    eval_params.setdefault("prompt_style", "book")

    # Load Goodreads data from DB
    db = GoodreadsDB(
        db_path=db_path,
        users_table=users_table,
        interactions_table=interactions_table,
        books_table=books_table,
        authors_table=authors_table,
    )
    db.initialize()

    # Split data into train and test sets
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
        min_eval_nonreview_ratings=eval_kwargs.get("min_eval_nonreview_ratings", DEFAULT_MIN_EVAL_NONREVIEW_RATINGS),
        prompting_params=eval_params,
        seed=seed,
    )
    return eval_data_split


def generate_user_preference_profiles(  # noqa: C901
    *,
    model_name: str,
    db_path: Path,
    users_table: str,
    interactions_table: str,
    books_table: str,
    authors_table: str,
    n_eval_users: int | None = None,
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    test_frac: float,
    validation_frac: float,
    eval_split: str,
    results_dir: Path,
    user_profiles_dir: Path,
    batch_size: int,
    seed: int,
    eval_params: dict[str, Any] | None = None,
    eval_points_dir: Path | None = None,
    log_level: str = "WARNING",
) -> list[User]:
    """Generate user preference profiles for Goodreads data and save to disk.

    Parameters
    ----------
    model_name : str
        Name of the model to use.
    db_path : Path
        Path to the database.
    users_table : str
        Name of the users table, by default DEFAULT_USERS_TABLE.
    interactions_table : str
        Name of the interactions table, by default DEFAULT_INTERACTIONS_TABLE.
    books_table : str
        Name of the books table, by default DEFAULT_BOOKS_TABLE.
    authors_table : str
        Name of the authors table, by default DEFAULT_AUTHORS_TABLE.
    n_eval_users : int
        Number of users to generate profiles for.
    test_frac : float
        Fraction of users to use for test set.
    validation_frac : float
        Fraction of users to use for validation set.
    eval_split : {"test", "validation"}
        Which split's users to generate profiles for.
    results_dir : Path
        Directory to save results, by default creates a timestamped directory.
    user_profiles_dir : Path
        Directory to save user profiles, by default uses the results directory.
    batch_size : int
        Batch size for processing evaluation samples, by default 500.
    seed : int
        Random seed for reproducibility, by default 42.
    eval_params : dict[str, Any], optional
        Additional evaluation parameters.
    eval_points_dir : Path, optional
        Directory where to save evaluation points pickle. If provided and the
        file already exists, the function will raise an error and exit. If
        provided and the file does not exist, evaluation points will be
        generated and saved to this directory. If not provided, evaluation
        points are not generated.
    log_level : str, optional
        Logging level for the console. Defaults to "WARNING".

    Returns
    -------
    list[User]
        A list of User objects with text profiles generated.
    """

    # Default empty eval params
    eval_params = eval_params or {}

    # Parse results directory
    results_dir = Path(results_dir or ".")
    results_file_prefix = f"{get_results_file_prefix(model_name)}_{eval_split}"

    # Set-up root logger to save all logs to a file
    LOG_FILE = results_dir / f"{results_file_prefix}_goodreads_user_profiles.log"
    setup_log_file(
        logger_name=None,
        file_path=LOG_FILE,
        console_level=getattr(logging, log_level),
        file_level=logging.DEBUG,
    )

    # Load environment variables
    loaded_env_vars = load_dotenv(Path(__file__).parent.parent / ".env")
    if not loaded_env_vars:
        logging.warning("No environment variables loaded; using default values")

    # Check if model name is a baseline
    if resolve_baseline_classifier(model_name):
        raise ValueError(f"Model `{model_name}` is a non-LLM baseline; cannot generate user profiles")

    # n_eval_users only sub-samples; say so
    if n_eval_users is not None:
        warnings.warn(
            "--n-eval-users sub-samples the evaluation users after the split is built. "
            "To cap the split itself, use --n-test-users / --n-validation-users.",
            UserWarning,
            stacklevel=2,
        )

    # Construct evaluation data split
    eval_data_split = construct_eval_data_split(
        db_path=db_path,
        users_table=users_table,
        interactions_table=interactions_table,
        books_table=books_table,
        authors_table=authors_table,
        test_frac=test_frac,
        validation_frac=validation_frac,
        n_test_users=n_test_users,
        n_validation_users=n_validation_users,
        eval_params=eval_params,
        seed=seed,
    )

    # Get path to user profiles file
    user_profiles_path = SerializedUserProfiles.get_user_profiles_file_path(
        user_profiles_dir=user_profiles_dir,
        eval_data_split=eval_data_split,
        model_name=model_name,
        eval_split=eval_split,
    )

    # Some users may have already had their profiles generated and saved to disk.
    # We pre-load them so that the new profiles fit into the same file.
    serialized_profiles = SerializedUserProfiles(user_profiles_path)
    if serialized_profiles.load():
        logging.warning(
            f"Found pre-generated profile data for {len(serialized_profiles.data)} users. "
            "Applying..."
        )
        serialized_profiles.apply_to_users(eval_data_split.db.users)

    # Initialize train/val/test users
    eval_data_split.initialize_users_split()
    if eval_split == "test":
        users_to_generate_profiles = eval_data_split.test_users_profile_data
    elif eval_split == "validation":
        users_to_generate_profiles = eval_data_split.val_users_profile_data
    else:
        raise ValueError(f"Invalid eval split: {eval_split}")

    # Create LLM classifier
    model_kwargs = get_params_with_prefix(eval_params, "model")
    llm_classifier = GoodReadsUserProfileLLMGenerator(
        model_name=model_name,
        batch_size=batch_size,
        seed=seed,
        **model_kwargs,
    )

    # Generate profiles only for a subset of users
    users_to_generate_profiles = maybe_subsample_users(
        users_to_generate_profiles,
        n_eval_users,
        seed,
    )

    # Generate user preference profiles on selected eval users
    # Guard: ensure all users are PROFILE users
    assert all(u.user_type == UserType.PROFILE for u in users_to_generate_profiles), \
        "Expected PROFILE users for profile generation"

    users_with_profiles = llm_classifier.generate_user_text_profiles(
        users_profiles=users_to_generate_profiles,
        use_only_text_reviews=True,
        overwrite_existing_profiles=False,
        show_pbar=True,
        # NOTE: This is handled by the eval_data_split when splitting user -> (user_profile, user_eval)
        # min_review_length=0,
    )

    # Update and save serialized profiles
    serialized_profiles.update_from_users(users_with_profiles)
    serialized_profiles.save()
    print(f"Saved serialized user profiles to `{serialized_profiles.file_path.as_posix()}`")

    # Save LLM API history
    history_path = results_dir / f"{results_file_prefix}_api_request_history.json"
    with open(history_path, "w") as f:
        json.dump(llm_classifier.history, f, indent=4)

    # Log API usage
    print(llm_classifier.get_api_client().tracker.get_stats_str())

    # Log classifier details
    from pprint import pprint
    pprint(llm_classifier.details, indent=4)

    generate_eval_points_if_requested(
        eval_points_dir=eval_points_dir,
        eval_split=eval_split,
        eval_data_split=eval_data_split,
        eval_params=eval_params,
        serialized_profiles=serialized_profiles,
        model_name=model_name,
        n_eval_users=n_eval_users,
    )

    return users_with_profiles


def main():
    """Main entry point for command line execution."""
    # Parse command line arguments
    parser = setup_goodreads_arg_parser()

    # Add user profiles path argument
    parser.add_argument(
        "--user-profiles-dir",
        type=Path,
        help=f"Path to the directory to save user profiles (default: {GOODREADS_USER_PROFILES_DIR})",
        default=GOODREADS_USER_PROFILES_DIR,
    )

    # Add n_eval_users argument
    parser.add_argument(
        "--n-eval-users",
        type=int,
        default=None,
        help="Number of user evaluation points to sample (default: all)",
    )

    # Add eval split argument
    parser.add_argument(
        "--eval-split",
        type=str,
        choices=["test", "validation"],
        default="test",
        help="Which split's users to use for profiles/eval generation (default: test)",
    )

    # Add eval points path argument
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
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )

    # Parse arguments
    args = parser.parse_args()
    if args.eval_param:
        print(f"Evaluation parameters: {args.eval_param}")

    args.db_path = maybe_copy_db_to_tmp(args.db_path, use_tmp_dir=args.use_tmp_dir)

    # Run evaluation with command line arguments
    generate_user_preference_profiles(
        model_name=args.model_name,
        db_path=args.db_path,
        interactions_table=args.interactions_table,
        users_table=args.users_table,
        books_table=args.books_table,
        authors_table=args.authors_table,
        n_eval_users=args.n_eval_users,
        n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users,
        test_frac=args.test_frac,
        validation_frac=args.validation_frac,
        eval_split=args.eval_split,
        results_dir=args.results_dir,
        user_profiles_dir=args.user_profiles_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        eval_params=args.eval_param,
        eval_points_dir=args.eval_points_dir,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
