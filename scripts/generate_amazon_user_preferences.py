#!/usr/bin/env python3
"""Create user preference profiles for Amazon Reviews 2023 data.

It constructs evaluation splits using
``AmazonDB``, generates LLM-based user preference summaries for the requested
split, optionally materializes evaluation points, and persists the serialized
profiles for downstream tasks (e.g., interactions evaluation).
"""

from __future__ import annotations

import json
import logging
import warnings
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from llms_for_md.classifiers.llm import AmazonUserProfileLLMGenerator
from llms_for_md.utils import get_params_with_prefix, setup_log_file
from llms_for_md.amazon_data.user import AmazonUser
from llms_for_md.amazon_data.prompts import get_prompt_config_for_category
from llms_for_md.generic_data import UserType

from utils.commons import get_results_file_prefix, maybe_copy_db_to_tmp, resolve_baseline_classifier
from utils.commons_amazon import (
    construct_eval_data_split,
    AMAZON_EVAL_POINTS_DIR,
    AMAZON_USER_PROFILES_DIR,
    setup_amazon_arg_parser,
)
from utils.amazon_eval_points import eval_points_dir_arg, resolve_eval_points_dir_arg, stamp_amazon_eval_points
from utils.serialized_user_profiles import SerializedUserProfiles
from utils.user_profile_generation import (
    generate_eval_points_if_requested,
    maybe_subsample_users,
)


def setup_user_profiles_arg_parser() -> ArgumentParser:
    """Create argument parser for Amazon user preference profile generation.

    This reuses :func:`utils.commons_amazon.setup_amazon_arg_parser` for shared
    arguments (model-name, db-path, seed, batch-size, test-frac, validation-frac,
    category, etc.) and adds user-preference-profile-specific arguments.

    Returns
    -------
    ArgumentParser
        Configured argument parser.
    """
    # Start with the shared Amazon argument parser
    parser = setup_amazon_arg_parser()
    parser.description = "Generate Amazon user preference profiles using LLMs"

    # Add user-preference-profile-specific arguments
    parser.add_argument(
        "--user-profiles-dir",
        type=Path,
        default=AMAZON_USER_PROFILES_DIR,
        help=(
            "Directory to save user profiles (default: "
            f"{AMAZON_USER_PROFILES_DIR.as_posix()})"
        ),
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
        help="Which split's users to use for profiles generation (default: test)",
    )
    parser.add_argument(
        "--eval-points-dir",
        type=eval_points_dir_arg,
        default=None,
        help=(
            "Directory where evaluation points should be stored when generated "
            f"(default: {AMAZON_EVAL_POINTS_DIR.as_posix()}). 'none': do not generate or write eval points. "
            "An existing eval-points file of the same name is never replaced (the run then fails after the "
            "profiles are saved)."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )

    return parser


def generate_user_preference_profiles(  # noqa: C901
    *,
    model_name: str,
    db_path: Path,
    n_eval_users: int,
    test_frac: float,
    validation_frac: float,
    eval_split: str,
    results_dir: Path,
    user_profiles_dir: Path,
    batch_size: int,
    seed: int,
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    eval_params: dict[str, Any] | None = None,
    eval_points_dir: Path | None = None,
    log_level: str = "WARNING",
    category: str | None = None,
) -> list[AmazonUser]:
    """Generate user preference profiles for Amazon users and persist them.

    Parameters
    ----------
    model_name : str
        Identifier of the LLM to use.
    db_path : pathlib.Path
        Path to the Amazon DuckDB database.
    n_eval_users : int
        Optional cap on how many users from the evaluation split to process.
    test_frac : float
        Fraction of users to allocate to the test split.
    validation_frac : float
        Fraction of users to allocate to the validation split.
    eval_split : {"test", "validation"}
        Which split's users to run on.
    results_dir : pathlib.Path
        Directory to store run logs and artifacts.
    user_profiles_dir : pathlib.Path
        Directory where serialized user profiles should be saved.
    batch_size : int
        Batch size for the LLM profile generator.
    seed : int
        Random seed for reproducibility.
    eval_params : dict, optional
        Additional evaluation arguments provided via ``--eval-param``.
    eval_points_dir : pathlib.Path, optional
        If provided, generated evaluation points are serialized under this
        directory.
    log_level : str, optional
        Logging level for the console. Defaults to "WARNING".
    category : str, optional
        Filter by Amazon product category.

    Returns
    -------
    list[llms_for_md.amazon_data.user.AmazonUser]
        Users enriched with text profiles.
    """

    # Default empty eval params
    eval_params = eval_params or {}

    # Parse results directory
    results_dir = Path(results_dir or ".")
    results_file_prefix = f"{get_results_file_prefix(model_name)}_{eval_split}"

    log_file = results_dir / f"{results_file_prefix}_amazon_user_profiles.log"
    setup_log_file(
        logger_name=None,
        file_path=log_file,
        console_level=getattr(logging, log_level),
        file_level=logging.DEBUG,
    )

    loaded_env_vars = load_dotenv(Path(__file__).parent.parent / ".env")
    if not loaded_env_vars:
        logging.warning("No environment variables loaded; using default values")

    # Check if model name is a baseline
    if resolve_baseline_classifier(model_name):
        raise ValueError(
            f"Model `{model_name}` is a non-LLM baseline; cannot generate user profiles"
        )

    # n_eval_users only sub-samples; say so
    if n_eval_users is not None:
        warnings.warn(
            "--n-eval-users sub-samples the evaluation users after the split is built. "
            "To cap the split itself, use --n-test-users / --n-validation-users.",
            UserWarning,
            stacklevel=2,
        )

    eval_data_split = construct_eval_data_split(
        db_path=db_path,
        test_frac=test_frac,
        validation_frac=validation_frac,
        eval_params=eval_params,
        seed=seed,
        category=category,
        n_test_users=n_test_users,
        n_validation_users=n_validation_users,
    )

    user_profiles_path = SerializedUserProfiles.get_user_profiles_file_path(
        user_profiles_dir=user_profiles_dir,
        eval_data_split=eval_data_split,
        model_name=model_name,
        eval_split=eval_split,
    )

    serialized_profiles = SerializedUserProfiles(user_profiles_path)
    if serialized_profiles.load(validate_against_eval_data_split=eval_data_split):
        logging.warning(
            "Found pre-generated profile data for %d users. Applying...",
            len(serialized_profiles.data),
        )
        serialized_profiles.apply_to_users(eval_data_split.db.users)

    eval_data_split.initialize_users_split()
    if eval_split == "test":
        users_source = eval_data_split.test_users_profile_data
    elif eval_split == "validation":
        users_source = eval_data_split.val_users_profile_data
    else:
        raise ValueError(f"Invalid eval split: {eval_split}")

    # Resolve category-specific system prompt
    prompt_config = get_prompt_config_for_category(category)
    system_prompt = prompt_config.get("user_profile_system_prompt")

    llm_classifier = AmazonUserProfileLLMGenerator(
        model_name=model_name,
        system_prompt=system_prompt,
        batch_size=batch_size,
        seed=seed,
        **get_params_with_prefix(eval_params, "model"),
    )

    users_source = maybe_subsample_users(
        users_source,
        n_eval_users,
        seed,
    )

    assert all(u.user_type == UserType.PROFILE for u in users_source), "Expected PROFILE users"

    users_with_profiles = llm_classifier.generate_user_text_profiles(
        users_profiles=users_source,
        use_only_text_reviews=True,
        overwrite_existing_profiles=False,
        show_pbar=True,
    )

    serialized_profiles.update_from_users(users_with_profiles)
    serialized_profiles.save()
    print(f"Saved serialized user profiles to `{serialized_profiles.file_path.as_posix()}`")

    history_path = results_dir / f"{results_file_prefix}_api_request_history.json"
    with open(history_path, "w") as file:
        json.dump(llm_classifier.history, file, indent=4)

    print(llm_classifier.get_api_client().tracker.get_stats_str())
    from pprint import pprint

    pprint(llm_classifier.details, indent=4)

    # Amazon eval points are written self-describing (parser version, build parameters) and never replace an
    # existing file. Both are opt-in arguments of the helper shared with the Goodreads script.
    generate_eval_points_if_requested(
        eval_points_dir=eval_points_dir,
        eval_split=eval_split,
        eval_data_split=eval_data_split,
        eval_params=eval_params,
        serialized_profiles=serialized_profiles,
        model_name=model_name,
        n_eval_users=n_eval_users,
        stamp_points=lambda points, generation_params: stamp_amazon_eval_points(
            points,
            eval_data_split=eval_data_split,
            generation_params=generation_params,
            eval_split=eval_split,
            builder=Path(__file__).name,
        ),
        overwrite=False,
    )

    return users_with_profiles


def main() -> None:
    """CLI entry point."""

    parser = setup_user_profiles_arg_parser()
    args = parser.parse_args()

    eval_params = args.eval_param or {}
    if eval_params:
        print(f"Evaluation parameters: {eval_params}")

    args.db_path = maybe_copy_db_to_tmp(args.db_path, use_tmp_dir=args.use_tmp_dir)

    generate_user_preference_profiles(
        model_name=args.model_name,
        db_path=args.db_path,
        n_eval_users=args.n_eval_users,
        test_frac=args.test_frac,
        validation_frac=args.validation_frac,
        eval_split=args.eval_split,
        results_dir=args.results_dir,
        user_profiles_dir=args.user_profiles_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users,
        eval_params=eval_params,
        eval_points_dir=resolve_eval_points_dir_arg(args.eval_points_dir, default=AMAZON_EVAL_POINTS_DIR),
        log_level=args.log_level,
        category=args.category,
    )


if __name__ == "__main__":
    main()
