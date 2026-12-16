#!/usr/bin/env python3
"""Runnable module to evaluate user-item interaction suggestions on Goodreads data."""
import json
import logging
import warnings
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm
from dotenv import load_dotenv

from llms_for_md.classifiers import BaseLLMClassifier
from llms_for_md.utils import setup_log_file, get_params_with_prefix
from llms_for_md.classifiers import (
    BaseRecommender,
    CollaborativeFilteringClassifier,
)
from llms_for_md.classifiers.llm import GoodReadsUserItemInteractionLLMClassifier

from utils.commons import (
    get_results_file_prefix,
    maybe_copy_db_to_tmp,
    resolve_baseline_classifier,
    sample_eval_points_by_user_id,
    sanitize_name,
)
from utils.commons_goodreads import setup_goodreads_arg_parser
from utils.eval_artifacts import save_user_interactions_eval_artifacts
from generate_goodreads_user_preferences import construct_eval_data_split
from utils.serialized_user_profiles import SerializedUserProfiles
from utils.serialized_eval_points import SerializedEvalPoints


def run_evaluation(     # noqa: C901
    *,
    model_name: str,
    db_path: Path,
    interactions_table: str,
    users_table: str,
    books_table: str,
    authors_table: str,
    n_eval_users: int,
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    n_train_users: int | None = None,
    n_train_interactions: int | None = None,
    test_frac: float,
    validation_frac: float,
    eval_split: str,
    results_dir: Path,
    user_profiles_path: Path,
    batch_size: int,
    seed: int,
    eval_params: dict[str, Any] = {},
    eval_points_path: Path = None,
    log_level: str = "WARNING",
    wandb_project: str | None = None,
) -> dict[str, Any]:
    """Run the Goodreads evaluation with the specified parameters.

    Parameters
    ----------
    model_name : str
        Name of the model to use.
    db_path : Path
        Path to Goodreads database.
    interactions_table : str
        Interactions table name.
    users_table : str
        Users table name.
    books_table : str
        Books table name.
    authors_table : str
        Authors table name.
    n_eval_users : int
        Number of users to sample for evaluation.
    n_test_users : int or None, optional
        Cap on the number of test-split users (applied during split construction).
    n_validation_users : int or None, optional
        Cap on the number of validation-split users (applied during split construction).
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
    test_frac : float
        Fraction of users for test set.
    validation_frac : float
        Fraction of users for validation set.
    eval_split : {"test", "validation"}
        Which split to use for generating evaluation points.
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
    eval_points_path : Path, optional
        Path to serialized evaluation points file. If provided, eval points
        will be loaded from this file. If not provided, eval points will be
        generated and optionally saved.
    log_level : str, optional
        Logging level for the console. Defaults to "WARNING".

    Returns
    -------
    dict[str, Any]
        Dictionary containing evaluation stats and artifact paths.
    """
    # Setup results directory and logging
    results_dir = Path(results_dir or ".")
    prefix = f"{get_results_file_prefix(model_name)}_{eval_split}"
    setup_log_file(
        logger_name=None,
        file_path=results_dir / f"{prefix}_goodreads_user_interactions_eval.log",
        console_level=getattr(logging, log_level),
        file_level=logging.DEBUG,
    )

    # Load environment
    load_dotenv(Path(__file__).parent.parent / ".env")

    # n_eval_users only sub-samples; say so
    if n_eval_users is not None:
        warnings.warn(
            "--n-eval-users sub-samples the evaluation users after the split is built. "
            "To cap the split itself, use --n-test-users / --n-validation-users.",
            UserWarning,
            stacklevel=2,
        )

    # Prepare data split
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
        n_train_users=n_train_users,
        n_train_interactions=n_train_interactions,
        eval_params=eval_params,
        seed=seed,
    )
    eval_data_split.initialize_users_split()

    # Load and apply profiles
    serialized_profiles = SerializedUserProfiles(user_profiles_path)
    assert serialized_profiles.load(), "Failed to load serialized profiles"
    if eval_split == "test":
        serialized_profiles.apply_to_users(eval_data_split.test_users)
        serialized_profiles.apply_to_users(eval_data_split.test_users_profile_data)
        serialized_profiles.apply_to_users(eval_data_split.test_users_eval_data)
    elif eval_split == "validation":
        serialized_profiles.apply_to_users(eval_data_split.val_users)
        serialized_profiles.apply_to_users(eval_data_split.val_users_profile_data)
        serialized_profiles.apply_to_users(eval_data_split.val_users_eval_data)
    else:
        raise ValueError(f"Invalid eval split: {eval_split}")

    # Instantiate classifier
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
            # NOTE: The partial_fit folds-in new users -- does not re-fit user and item embeddings!
            classifier.partial_fit(
                eval_data_split.test_users_profile_data
                if eval_split == "test" else eval_data_split.val_users_profile_data
            )

    # Case for LLM classifiers
    else:
        classifier = GoodReadsUserItemInteractionLLMClassifier(
            model_name=model_name,
            batch_size=batch_size,
            seed=seed,
            **model_kwargs,
        )

    # Load or generate evaluation points
    # -> If eval_points_path is provided, try to load eval points from file
    #    -> If file doesn't exist, generate eval points and save to the specified path
    #    -> If file exists, load eval points from file
    # -> Else, generate eval points (without saving to disk)
    all_eval_points = None
    if eval_points_path:
        logging.info(f"{eval_points_path.as_posix()=}")
        # Try to load eval points from file
        data_kwargs_for_hash = get_params_with_prefix(eval_params, "data")
        data_kwargs_for_hash.setdefault(
            "filter_users_without_profiles",
            isinstance(classifier, BaseLLMClassifier),
        )
        data_kwargs_for_hash["eval_split"] = eval_split

        serialized_eval_points = SerializedEvalPoints(eval_points_path)
        if serialized_eval_points.load(
            validate_against_eval_data_split=eval_data_split,
            validate_against_generation_params=data_kwargs_for_hash,
        ):
            logging.info(f"Loaded {len(serialized_eval_points.data)} eval points from `{eval_points_path.as_posix()}`")
            all_eval_points = serialized_eval_points.data

    if not all_eval_points:
        # Generate eval points
        data_kwargs = get_params_with_prefix(eval_params, "data")
        data_kwargs.setdefault("filter_users_without_profiles", isinstance(classifier, BaseLLMClassifier))
        data_kwargs["eval_split"] = eval_split
        all_eval_points = list(
            tqdm(
                eval_data_split.generate_evaluation_data_points(**data_kwargs),
                desc="Generating evaluation points",
            )
        )

        # Optionally save generated eval points for future use
        if eval_points_path:
            serialized_eval_points = SerializedEvalPoints(eval_points_path)
            serialized_eval_points.save(all_eval_points)
            logging.info(f"Saved {len(all_eval_points)} eval points to `{eval_points_path.as_posix()}`")

    assert all_eval_points is not None and len(all_eval_points) > 0, \
        "Failed to load or generate evaluation points"

    # Sample eval points if n_eval_users is specified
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
                f"Not enough evaluation points; requested {n_eval_users} but "
                f"only {len(all_eval_points)} available. Using all available points."
            )

    # Run predictions per user
    if isinstance(classifier, BaseRecommender):
        predictions = classifier.predict_proba_user_interactions(
            samples=eval_points,
            show_pbar=True,
            update_user_factors=False,
        )
    elif isinstance(classifier, BaseLLMClassifier):
        from utils.predictions_checkpoint import run_checkpointed_llm_predictions
        # Clean wandb run name: model + split + n_users (wandb timestamps the
        # run itself, so don't prepend our own).
        sanitized_model = sanitize_name(model_name, omit_org=True)
        wandb_run_name = f"{sanitized_model}_{eval_split}_n{len(eval_points)}"
        predictions = run_checkpointed_llm_predictions(
            classifier=classifier,
            eval_points=eval_points,
            wandb_project=wandb_project,
            wandb_run_name=wandb_run_name,
            wandb_config={
                "model_name": model_name,
                "eval_split": eval_split,
                "n_eval_users": len(eval_points),
                "user_profiles_path": str(user_profiles_path),
                "eval_points_path": (
                    str(eval_points_path) if eval_points_path else None
                ),
                "results_dir": str(results_dir),
                "batch_size": batch_size,
                "seed": seed,
                "eval_params": eval_params,
            },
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
        eval_points_path=eval_points_path,
        user_profiles_path=user_profiles_path,
    )
    logging.info(json.dumps(eval_stats, indent=4))
    print(json.dumps(eval_stats, indent=4))

    return eval_stats


def main():
    """Main entry point for command line execution."""
    # Parse command line arguments
    parser = setup_goodreads_arg_parser()

    # Add n_eval_users argument
    parser.add_argument(
        "--n-eval-users",
        type=int,
        default=None,
        help="Number of user evaluation points to sample (default: all)",
    )

    # Add user profiles path argument
    parser.add_argument(
        "--user-profiles-path",
        type=Path,
        required=True,
        help="Path to serialized user profiles JSON",
    )

    # Add eval points path argument
    parser.add_argument(
        "--eval-points-path",
        type=Path,
        default=None,
        help="Path to serialized evaluation points file (optional)",
    )

    # Add eval split argument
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
    # W&B logging (opt-in) of the LLM prediction loop; the non-LLM models ignore it.
    # WANDB_API_KEY must be present in the environment.
    parser.add_argument(
        "--wandb-project", type=str, default=None,
        help="If set, log per-user inference metrics of an LLM evaluation to W&B under this "
             "project.",
    )

    # Parse arguments
    args = parser.parse_args()

    if args.eval_param:
        print(f"Evaluation parameters: {args.eval_param}")

    args.db_path = maybe_copy_db_to_tmp(args.db_path, use_tmp_dir=args.use_tmp_dir)

    # Run evaluation with command line arguments
    run_evaluation(
        model_name=args.model_name,
        db_path=args.db_path,
        interactions_table=args.interactions_table,
        users_table=args.users_table,
        books_table=args.books_table,
        authors_table=args.authors_table,
        n_eval_users=args.n_eval_users,
        n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users,
        n_train_users=args.n_train_users,
        n_train_interactions=args.n_train_interactions,
        test_frac=args.test_frac,
        validation_frac=args.validation_frac,
        eval_split=args.eval_split,
        results_dir=args.results_dir,
        user_profiles_path=args.user_profiles_path,
        batch_size=args.batch_size,
        seed=args.seed,
        eval_params=args.eval_param,
        eval_points_path=args.eval_points_path,
        log_level=args.log_level,
        wandb_project=args.wandb_project,
    )


if __name__ == "__main__":
    main()
