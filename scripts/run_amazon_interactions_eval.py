#!/usr/bin/env python3
"""Evaluate user-item interaction suggestions on Amazon Reviews 2023 data."""
from __future__ import annotations

import json
import logging
import warnings
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
from tqdm.auto import tqdm

from llms_for_md.classifiers import (
    BaseRecommender,
    CollaborativeFilteringClassifier,
    BaseLLMClassifier,
)
from llms_for_md.classifiers.llm import AmazonUserItemInteractionLLMClassifier
from llms_for_md.amazon_data.prompts import get_prompt_config_for_category
from llms_for_md.generic_data import BaseUser
from llms_for_md.utils import get_params_with_prefix, setup_log_file

from utils.commons import (
    get_results_file_prefix,
    maybe_copy_db_to_tmp,
    resolve_baseline_classifier,
    sample_eval_points_by_user_id,
)
from utils.commons_amazon import (
    AMAZON_EVAL_POINTS_DIR,
    construct_eval_data_split,
    setup_amazon_arg_parser,
)
from utils.amazon_eval_points import (
    check_profiles_match_eval_points,
    eval_points_dir_arg,
    eval_points_provenance,
    resolve_eval_points_dir_arg,
    resolve_eval_points_file,
    stamp_amazon_eval_points,
)
from utils.eval_artifacts import save_user_interactions_eval_artifacts
from utils.serialized_eval_points import SerializedEvalPoints
from utils.serialized_user_profiles import SerializedUserProfiles


def _count_users_without_profiles(users: Sequence[BaseUser]) -> int:
    """Count users that have missing or empty text profiles."""
    return sum(
        1 for u in users
        if u.text_profile is None or u.text_profile == ""
    )


def run_evaluation(  # noqa: C901
    *,
    model_name: str,
    db_path: Path,
    n_eval_users: int | None,
    test_frac: float,
    validation_frac: float,
    eval_split: str,
    results_dir: Path,
    user_profiles_path: Path,
    batch_size: int,
    seed: int,
    eval_params: dict[str, Any] | None = None,
    eval_points_dir: Path | None = None,
    log_level: str = "WARNING",
    category: str | None = None,
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    n_train_users: int | None = None,
    n_train_interactions: int | None = None,
    eval_points_path: Path | None = None,
) -> dict[str, Any]:
    """Run the Amazon interactions evaluation for the specified configuration.

    Parameters
    ----------
    model_name : str
        Name of the model to use.
    db_path : Path
        Path to the Amazon DuckDB database.
    n_eval_users : int or None
        Number of users to sample for evaluation. ``None`` uses all.
    test_frac : float
        Fraction of users for the test split.
    validation_frac : float
        Fraction of users for the validation split.
    eval_split : {"test", "validation"}
        Which split to evaluate on.
    results_dir : Path
        Directory to save results.
    user_profiles_path : Path
        Path to serialized user profiles JSON.
    batch_size : int
        Batch size for LLM classifier.
    seed : int
        Random seed for reproducibility.
    eval_params : dict[str, Any], optional
        Extra parameters for evaluation and model.
    eval_points_dir : Path, optional
        Directory where evaluation points are stored. If provided, eval
        points will be loaded from / saved to this directory.
    log_level : str, optional
        Logging level for the console. Defaults to ``"WARNING"``.
    category : str, optional
        Amazon product category filter.
    n_test_users : int or None, optional
        Maximum number of test users.
    n_validation_users : int or None, optional
        Maximum number of validation users.
    n_train_users : int or None, optional
        Hard cap on the number of training users used to fit the model
        (subsampled uniformly at random after the train/val/test split,
        deterministic per ``seed``). When ``None`` (default), all train
        users are used. Mutually exclusive with ``n_train_interactions``.
    n_train_interactions : int or None, optional
        Target number of training interactions. When set, train users are
        accumulated in shuffled order until cumulative interactions cross
        the target (deterministic per ``seed``). Actual achieved counts
        are recorded in eval_stats data_details. Mutually exclusive with
        ``n_train_users``.
    eval_points_path : Path or None, optional
        An eval-points pickle to load (``--eval-points-path``). Load only: the
        file must exist, its hash must match the job's ``data_*`` params
        (strict), and nothing is generated or written. Mutually exclusive
        with ``eval_points_dir``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing evaluation stats and artifact paths.
    """
    eval_params = eval_params or {}
    if eval_points_path is not None and eval_points_dir is not None:
        raise ValueError("Pass either eval_points_path (load only) or eval_points_dir, not both")

    results_dir = Path(results_dir or ".")
    prefix = f"{get_results_file_prefix(model_name)}_{eval_split}"
    setup_log_file(
        logger_name=None,
        file_path=results_dir / f"{prefix}_amazon_user_interactions_eval.log",
        console_level=getattr(logging, log_level),
        file_level=logging.DEBUG,
    )

    load_dotenv(Path(__file__).parent.parent / ".env")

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
        test_frac=test_frac,
        validation_frac=validation_frac,
        n_test_users=n_test_users,
        n_validation_users=n_validation_users,
        n_train_users=n_train_users,
        n_train_interactions=n_train_interactions,
        eval_params=eval_params,
        seed=seed,
        category=category,
    )
    eval_data_split.initialize_users_split()

    # Load and apply user profiles
    serialized_user_profiles = SerializedUserProfiles(user_profiles_path)
    assert serialized_user_profiles.load(
        validate_against_eval_data_split=eval_data_split
    ), "Failed to load serialized user profiles"
    if eval_split == "test":
        serialized_user_profiles.apply_to_users(eval_data_split.test_users)
        serialized_user_profiles.apply_to_users(eval_data_split.test_users_profile_data)
        serialized_user_profiles.apply_to_users(eval_data_split.test_users_eval_data)
    elif eval_split == "validation":
        serialized_user_profiles.apply_to_users(eval_data_split.val_users)
        serialized_user_profiles.apply_to_users(eval_data_split.val_users_profile_data)
        serialized_user_profiles.apply_to_users(eval_data_split.val_users_eval_data)
    else:
        raise ValueError(f"Invalid eval split: {eval_split}")

    # Resolve classifier
    model_kwargs = get_params_with_prefix(eval_params, "model")
    # Eval param ``model_seed`` (optional): another seed for a baseline's fit, on the same data split (``seed``); an
    # error for a model that takes no fit seed, LLMs included (see resolve_baseline_classifier)
    model_seed = model_kwargs.pop("seed", None)
    classifier = resolve_baseline_classifier(
        model_name=model_name,
        seed=seed,
        eval_split=eval_split,
        model_seed=model_seed,
        **model_kwargs,
    )
    if classifier:
        classifier.fit(eval_data_split.train_users)
        if isinstance(classifier, CollaborativeFilteringClassifier):
            classifier.partial_fit(
                eval_data_split.test_users_profile_data
                if eval_split == "test"
                else eval_data_split.val_users_profile_data
            )
    else:
        # Use Amazon-specific LLM classifier with optional category system prompt
        prompt_config = get_prompt_config_for_category(category)
        system_prompt = prompt_config.get("interaction_system_prompt")
        classifier = AmazonUserItemInteractionLLMClassifier(
            model_name=model_name,
            system_prompt=system_prompt,
            batch_size=batch_size,
            seed=seed,
            **model_kwargs,
        )

    # Load or generate evaluation points
    all_eval_points = None
    eval_points_loaded_from_disk = False
    resolved_eval_points_path: Path | None = None
    data_kwargs_for_hash = get_params_with_prefix(eval_params, "data")
    data_kwargs_for_hash.setdefault(
        "filter_users_without_profiles",
        isinstance(classifier, BaseLLMClassifier),
    )
    data_kwargs_for_hash["eval_split"] = eval_split
    if n_eval_users is not None:
        data_kwargs_for_hash["n_users"] = n_eval_users

    if eval_points_path is not None:
        # Explicit file: load only, strict hash validation, never generate or write.
        if not eval_points_path.is_file():
            raise FileNotFoundError(f"--eval-points-path does not exist: {eval_points_path}")
        logging.info("Loading eval points from --eval-points-path: %s", eval_points_path.as_posix())
        serialized_eval_points = SerializedEvalPoints(eval_points_path)
        if not serialized_eval_points.load(
            validate_against_eval_data_split=eval_data_split,
            validate_against_generation_params=data_kwargs_for_hash,
            strict=True,
        ) or not serialized_eval_points.data:
            raise ValueError(f"No eval points could be loaded from {eval_points_path}")
        all_eval_points = serialized_eval_points.data
        eval_points_loaded_from_disk = True
        resolved_eval_points_path = eval_points_path
    elif eval_points_dir:
        # Resolve eval_points_dir to the actual .pkl file by globbing for
        # files that match the split and generation hashes.
        split_hash = eval_data_split.hash()
        generation_hash = eval_data_split.generation_hash(**data_kwargs_for_hash)
        matching_file = resolve_eval_points_file(
            eval_points_dir, split_hash=split_hash, generation_hash=generation_hash,
        )
        if matching_file is not None:
            logging.info("Resolved eval points file: %s", matching_file.as_posix())
            serialized_eval_points = SerializedEvalPoints(matching_file)
            if serialized_eval_points.load(
                validate_against_eval_data_split=eval_data_split,
                validate_against_generation_params=data_kwargs_for_hash,
            ):
                logging.info("Loaded %d eval points from disk", len(serialized_eval_points.data))
                all_eval_points = serialized_eval_points.data
                eval_points_loaded_from_disk = True
                resolved_eval_points_path = matching_file
        else:
            logging.warning(
                "No eval points files matching split hash %s in %s",
                split_hash, eval_points_dir.as_posix(),
            )

    if not all_eval_points:
        logging.warning(
            "No eval points found on disk (eval_points_dir=%s)",
            eval_points_dir.as_posix() if eval_points_dir else "None",
        )

        # Generation ignores n_eval_users (it only sub-samples afterwards), although the lookup above hashes it.
        data_kwargs = {k: v for k, v in data_kwargs_for_hash.items() if k != "n_users" or n_eval_users is None}
        # New Amazon eval points are self-describing: they carry the parser version and their build parameters.
        all_eval_points = stamp_amazon_eval_points(
            list(
                tqdm(
                    eval_data_split.generate_evaluation_data_points(**data_kwargs),
                    desc="Generating evaluation points",
                )
            ),
            eval_data_split=eval_data_split,
            generation_params=data_kwargs,
            eval_split=eval_split,
            builder=Path(__file__).name,
        )
        if eval_points_dir:
            resolved_eval_points_path = SerializedEvalPoints.get_eval_points_file_path(
                eval_points_dir=eval_points_dir,
                eval_data_split=eval_data_split,
                eval_data_points=all_eval_points,
                model_name=model_name,
                generation_params=data_kwargs,
                eval_split=eval_split,
            )
            serialized_eval_points = SerializedEvalPoints(resolved_eval_points_path)
            # Never replace an existing pickle (another job's draw may differ under the same name).
            serialized_eval_points.save(all_eval_points, overwrite=False)
            logging.info(
                "Saved %d eval points to `%s`", len(all_eval_points), resolved_eval_points_path.as_posix(),
            )

    assert all_eval_points, "Failed to load or generate evaluation points"

    # Re-apply user profiles to eval points loaded from disk (their embedded
    # user_profile objects are separate instances from the eval_data_split users)
    if eval_points_loaded_from_disk:
        users_in_eval_points = [ep.user_profile for ep in all_eval_points]
        # Compare first: re-applying skips users that are absent from the profile JSON, and those would silently
        # keep the text embedded in the pickle. LLM classifiers read that text, so for them a mismatch is fatal.
        check_profiles_match_eval_points(
            all_eval_points,
            serialized_user_profiles.data,
            strict=isinstance(classifier, BaseLLMClassifier),
            profiles_source=user_profiles_path,
        )
        n_users_missing = _count_users_without_profiles(users_in_eval_points)
        if n_users_missing > 0:
            logging.warning(
                "Loaded eval points contain %d/%d users without text profiles. "
                "Re-applying profiles from serialized user profiles.",
                n_users_missing,
                len(users_in_eval_points),
            )
        serialized_user_profiles.apply_to_users(users_in_eval_points)
        logging.info(
            "Applied user profiles to %d users within loaded eval points",
            len(users_in_eval_points),
        )

    eval_points_info = eval_points_provenance(
        resolved_eval_points_path, all_eval_points, loaded_from_disk=eval_points_loaded_from_disk,
    )
    logging.info("Eval points provenance: %s", json.dumps(eval_points_info, default=str))

    # Subsample eval points if requested
    eval_points = all_eval_points
    if n_eval_users is not None:
        if len(all_eval_points) >= n_eval_users:
            eval_points = sample_eval_points_by_user_id(
                all_eval_points=all_eval_points,
                n_eval_users=n_eval_users,
                seed=seed,
            )
        else:
            logging.warning(
                "Requested %d eval users but only %d available. Using all available points.",
                n_eval_users,
                len(all_eval_points),
            )

    # Run predictions
    if isinstance(classifier, BaseRecommender):
        predictions = classifier.predict_proba_user_interactions(
            samples=eval_points,
            show_pbar=True,
            update_user_factors=False,
        )
    elif isinstance(classifier, BaseLLMClassifier):
        from utils.predictions_checkpoint import run_checkpointed_llm_predictions
        predictions = run_checkpointed_llm_predictions(
            classifier=classifier,
            eval_points=eval_points,
        )
    else:
        raise ValueError(f"Unsupported classifier type: {type(classifier)}")

    # Compute and save artifacts
    eval_stats = save_user_interactions_eval_artifacts(
        user_eval_points=eval_points,
        predictions=predictions,
        classifier=classifier,
        eval_data_split=eval_data_split,
        results_dir=results_dir,
        results_file_prefix=prefix,
        eval_split=eval_split,
        eval_points_path=resolved_eval_points_path or eval_points_dir,
        user_profiles_path=user_profiles_path,
        extra_eval_stats={"eval_points": eval_points_info},
    )
    logging.info(json.dumps(eval_stats, indent=4))
    print(json.dumps(eval_stats, indent=4))

    return eval_stats


def setup_amazon_interactions_eval_arg_parser() -> ArgumentParser:
    """Create the argument parser for Amazon interactions evaluation.

    This reuses :func:`utils.commons_amazon.setup_amazon_arg_parser` for shared
    arguments and adds evaluation-specific options.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = setup_amazon_arg_parser()
    parser.description = "Evaluate Amazon user-item interaction predictions"

    parser.add_argument(
        "--n-eval-users",
        type=int,
        default=None,
        help="Number of user evaluation points to sample after the split is built (default: all). "
             "To cap the split itself, use --n-test-users / --n-validation-users.",
    )
    parser.add_argument(
        "--user-profiles-path",
        type=Path,
        required=True,
        help="Path to serialized user profiles JSON",
    )
    parser.add_argument(
        "--eval-points-dir",
        type=eval_points_dir_arg,
        default=None,
        help=(
            "Directory where evaluation points are looked up (by split and generation hash) and, when none match, "
            f"generated and saved (default: {AMAZON_EVAL_POINTS_DIR.as_posix()}). 'none': never read or write "
            "eval-point files (generate in memory). Mutually exclusive with --eval-points-path."
        ),
    )
    parser.add_argument(
        "--eval-points-path",
        type=Path,
        default=None,
        help=(
            "Eval-points pickle to load. Load only: the file must exist and match the job's data_* params "
            "(strict hash check); nothing is generated or written. Mutually exclusive with --eval-points-dir."
        ),
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        choices=["test", "validation"],
        default="test",
        help="Which split's users to evaluate on (default: test)",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    parser = setup_amazon_interactions_eval_arg_parser()
    args = parser.parse_args()

    if args.eval_param:
        print(f"Evaluation parameters: {args.eval_param}")

    if args.eval_points_path is not None and args.eval_points_dir is not None:
        parser.error("--eval-points-path and --eval-points-dir are mutually exclusive")
    eval_points_dir = (
        None if args.eval_points_path is not None
        else resolve_eval_points_dir_arg(args.eval_points_dir, default=AMAZON_EVAL_POINTS_DIR)
    )
    if args.eval_points_path is not None and not args.eval_points_path.is_file():
        parser.error(f"--eval-points-path does not exist: {args.eval_points_path}")

    args.db_path = maybe_copy_db_to_tmp(args.db_path, use_tmp_dir=args.use_tmp_dir)

    run_evaluation(
        model_name=args.model_name,
        db_path=args.db_path,
        n_eval_users=args.n_eval_users,
        test_frac=args.test_frac,
        validation_frac=args.validation_frac,
        eval_split=args.eval_split,
        results_dir=args.results_dir,
        user_profiles_path=args.user_profiles_path,
        batch_size=args.batch_size,
        seed=args.seed,
        eval_params=args.eval_param,
        eval_points_dir=eval_points_dir,
        log_level=args.log_level,
        category=args.category,
        n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users,
        n_train_users=args.n_train_users,
        n_train_interactions=args.n_train_interactions,
        eval_points_path=args.eval_points_path,
    )


if __name__ == "__main__":
    main()
