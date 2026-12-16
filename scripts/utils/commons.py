import re
import ast
import json
import logging
import shutil
from pathlib import Path
from datetime import datetime
from argparse import ArgumentParser, Action
from typing import Any, Callable

import numpy as np

from llms_for_md.classifiers import BaseClassifier
from llms_for_md.classifiers import (
    PopularityClassifier,
    RandomClassifier,
    CollaborativeFilteringClassifier,
    TabularClassifier,
    SupervisedTabularClassifier,
)

# Global defaults
DEFAULT_TEST_FRAC = 0.01
DEFAULT_VALIDATION_FRAC = 0.01

REPO_ROOT = Path(__file__).resolve().parents[2]

# Defaults for user profile generation
DEFAULT_MIN_PROFILE_REVIEWS = 5
DEFAULT_MIN_PROFILE_REVIEW_LEN = 500
DEFAULT_MIN_EVAL_NONREVIEW_RATINGS = 10


def maybe_copy_db_to_tmp(db_path: Path, *, use_tmp_dir: bool) -> Path:
    """Optionally copy the dataset DB file into /tmp and return the path to use.

    Parameters
    ----------
    db_path : Path
        Path to the DB file.
    use_tmp_dir : bool
        If True, copy the file to ``/tmp/<db_path.name>`` and return that path.

    Returns
    -------
    Path
        The path that should be used for downstream DB access.
    """
    if not use_tmp_dir:
        return db_path

    tmp_db_path = Path("/tmp") / db_path.name
    logger = logging.getLogger(__name__)

    if tmp_db_path.exists() and tmp_db_path.stat().st_size == db_path.stat().st_size:
        logger.info("DB already in /tmp with matching size, skipping copy: %s", tmp_db_path.as_posix())
    else:
        logger.info("Copying DB to /tmp: %s -> %s", db_path.as_posix(), tmp_db_path.as_posix())
        shutil.copy(db_path, tmp_db_path)

    return tmp_db_path


def maybe_copy_cache_dir_to_tmp(cache_dir: Path, *, use_tmp_dir: bool) -> Path:
    """Optionally copy a models cache directory into /tmp and return the path to use.

    This is mainly intended for SentenceTransformers / HF caches on shared filesystems.

    Parameters
    ----------
    cache_dir : Path
        Directory containing cached models.
    use_tmp_dir : bool
        If True, copy the directory to ``/tmp/models`` (merging if it exists) and
        return that path.

    Returns
    -------
    Path
        The cache directory path that should be used for downstream model loads.
    """
    if not use_tmp_dir:
        return cache_dir

    tmp_cache_dir = Path("/tmp/models")
    logger = logging.getLogger(__name__)
    logger.info(
        "Copying models cache-dir to /tmp: %s -> %s",
        cache_dir.as_posix(),
        tmp_cache_dir.as_posix(),
    )
    shutil.copytree(cache_dir, tmp_cache_dir, dirs_exist_ok=True)
    return tmp_cache_dir


class KeyValueAction(Action):
    def __init__(self, option_strings, dest, **kwargs):
        # we want exactly one argument after each flag
        super().__init__(option_strings, dest, nargs=None, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        # split into key and raw value
        key, sep, val_str = values.partition('=')
        if not sep:
            parser.error(f"{option_string} expects KEY=VALUE (got: {values!r})")

        # try to convert to a Python literal (int, float, bool, list, dict, etc.)
        try:
            val = ast.literal_eval(val_str)
        except (ValueError, SyntaxError):
            # fall back to string if it isn't a literal
            val = val_str

        # grab or create the dict on the namespace
        current = getattr(namespace, self.dest, None)
        if current is None:
            current = {}
        current[key] = val
        setattr(namespace, self.dest, current)


def build_shared_arg_parser(
    *,
    description: str,
    parse_db_path: Callable[[str], Path],
    default_results_dir: Path,
    default_test_frac: float = DEFAULT_TEST_FRAC,
    default_validation_frac: float = DEFAULT_VALIDATION_FRAC,
    db_path_help: str | None = None,
) -> ArgumentParser:
    """Create an argument parser with CLI options shared across datasets.

    Parameters
    ----------
    description : str
        Human-readable description forwarded to :class:`argparse.ArgumentParser`.
    parse_db_path : Callable[[str], pathlib.Path]
        Callback that interprets the ``--db-path`` argument for the dataset.
    default_results_dir : pathlib.Path
        Directory used as the default value for ``--results-dir``.
    default_test_frac : float, optional
        Default fraction of users allocated to the test split.
    default_validation_frac : float, optional
        Default fraction of users allocated to the validation split.
    db_path_help : str, optional
        Custom help string for ``--db-path``. Falls back to a generic message.

    Returns
    -------
    argparse.ArgumentParser
        Parser instance populated with the shared CLI arguments.
    """
    parser = ArgumentParser(description=description)

    # Mandatory arguments
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Name of the model to use for evaluation",
    )

    parser.add_argument(
        "--db-path",
        type=parse_db_path,
        required=True,
        help=db_path_help
        or "Path to the dataset database. Use dataset-specific sentinels if supported.",
    )

    # Optional arguments with defaults
    parser.add_argument(
        "--test-frac",
        type=float,
        default=default_test_frac,
        help=f"Fraction of users to allocate to the test split (default: {default_test_frac})",
    )

    parser.add_argument(
        "--validation-frac",
        type=float,
        default=default_validation_frac,
        help=(
            "Fraction of users to allocate to the validation split "
            f"(default: {default_validation_frac})"
        ),
    )

    parser.add_argument(
        "--n-test-users",
        type=int,
        default=None,
        help=(
            "Maximum number of test users. The actual count is "
            "min(int(n_total * test_frac), n_test_users). "
            "When not set, only --test-frac determines the count."
        ),
    )

    parser.add_argument(
        "--n-validation-users",
        type=int,
        default=None,
        help=(
            "Maximum number of validation users. The actual count is "
            "min(int(n_total * validation_frac), n_validation_users). "
            "When not set, only --validation-frac determines the count."
        ),
    )

    parser.add_argument(
        "--n-train-users",
        type=int,
        default=None,
        help=(
            "Hard cap on the number of training users used to fit the model. "
            "When set, the train split is subsampled uniformly at random "
            "(without replacement) after the train/val/test split, deterministic "
            "per --seed. If the cap is >= the available train pool, all train "
            "users are kept and a warning is logged. When not set, all train "
            "users are used. Mutually exclusive with --n-train-interactions."
        ),
    )

    parser.add_argument(
        "--n-train-interactions",
        type=int,
        default=None,
        help=(
            "Target number of training interactions used to fit the model. "
            "When set, train users are shuffled (deterministic per --seed) "
            "and accumulated until cumulative interactions >= target; "
            "actual count is always >= target with a small overshoot bounded "
            "by the last user's interactions. If the full pool's interaction "
            "sum is below the target, all train users are kept and a warning "
            "is logged. The achieved counts are recorded in eval_stats "
            "data_details as n_train_interactions_actual and "
            "n_train_users_actual. Mutually exclusive with --n-train-users."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=250,
        help="Batch size for processing evaluation samples (default: 250)",
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results_dir,
        help=f"Directory to save results (default: {default_results_dir.as_posix()})",
    )

    # Cluster options
    parser.add_argument(
        "--use-tmp-dir",
        action="store_true",
        help="Copy the database to /tmp before using it (default: False)",
    )

    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory to load local models from (default: None)",
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory to cache local models in (default: None)",
    )

    # Additional evaluation parameters
    parser.add_argument(
        "--eval-param",
        "--eval-params",
        action=KeyValueAction,
        metavar="KEY=VALUE",
        default={},
        help=(
            "Additional evaluation parameters in the format --eval-param KEY=VALUE "
            "(can be used multiple times)"
        ),
    )

    return parser


def sanitize_name(name: str, *, omit_org: bool = False) -> str:
    """Sanitize a name for use in a filename."""
    if omit_org:
        if "/" in name:
            name = name.split("/")[-1]
        if "--" in name:
            name = name.split("--")[-1]
    sanitized = re.sub(r"[^a-zA-Z0-9]", "_", name.lower())
    return re.sub(r"_+", "_", sanitized).strip("_")


def infer_dataset_tag_from_eval_data_split(eval_data_split) -> str:
    """Infer a stable dataset tag for constructing standardized filenames.

    This is intentionally lightweight (duck-typed) to avoid coupling the scripts
    utilities too tightly to specific EvalDataSplit classes.

    The tag always starts with the datasource name derived from the DB class
    (e.g. ``"amazon"``, ``"goodreads"``), followed by sub-category
    qualifiers when available:

    * Goodreads: genre from ``_interactions_table``
      (e.g. ``"goodreads_fantasy_paranormal"``)
    * Amazon: product category from ``_category``
      (e.g. ``"amazon_toys_games"``)
    """

    db = getattr(eval_data_split, "db", None)

    # Step 1: Derive datasource prefix from DB class name (always)
    datasource = ""
    db_class_name = getattr(db, "__class__", type("UnknownDB", (), {})).__name__
    if isinstance(db_class_name, str):
        if db_class_name.lower().endswith("db") and len(db_class_name) > 2:
            db_class_name = db_class_name[:-2]
        datasource = sanitize_name(db_class_name)

    # Step 2: Collect sub-category parts from DB-specific attributes
    sub_parts: list[str] = []

    # Goodreads: extract genre from _interactions_table
    table_name = getattr(db, "_interactions_table", None)
    if isinstance(table_name, str) and table_name:
        cleaned = table_name.replace("reviews_and_interactions_", "").strip("_")
        if cleaned:
            sub_parts.append(sanitize_name(cleaned))

    # Amazon: extract the product category
    category = getattr(db, "_category", None)
    if isinstance(category, str) and category.strip():
        sub_parts.append(sanitize_name(category))

    # Step 3: Compose final tag
    if datasource and sub_parts:
        return datasource + "_" + "_".join(sub_parts)
    if datasource:
        return datasource
    if sub_parts:
        return "_".join(sub_parts)
    return "dataset"


def write_appendix_statistics(
    eval_data_split,
    *,
    results_dir: Path,
    basic_summary: dict[str, Any] | None = None,
    include_dataset: bool = False,
    filename: str = "appendix_stats.json",
) -> Path:
    """Compute detailed appendix statistics and write them to ``results_dir``.

    Bundles the basic split summary (``get_eval_data_split_summary``) with the
    detailed per-representation statistics (``get_appendix_statistics``) into a
    single JSON file consumed by the appendix-report builder. Distributions in
    the detailed statistics are pre-binned (histograms) so the figures can be
    drawn later without re-reading the database.

    Parameters
    ----------
    eval_data_split : EvalDataSplit
        An initialized split (``initialize_users_split`` already called).
    results_dir : pathlib.Path
        Directory to write the JSON file into (created if missing).
    basic_summary : dict, optional
        Output of ``get_eval_data_split_summary`` to embed for convenience.
        Recomputed when not provided.
    include_dataset : bool, optional
        Forwarded to ``get_appendix_statistics``; when True also computes the
        (expensive) full-database distributions. Defaults to False.
    filename : str, optional
        Output file name (default ``"appendix_stats.json"``).

    Returns
    -------
    pathlib.Path
        The path of the written JSON file.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if basic_summary is None:
        basic_summary = eval_data_split.get_eval_data_split_summary()

    payload = {
        "dataset_tag": infer_dataset_tag_from_eval_data_split(eval_data_split),
        "split_details": eval_data_split.details,
        "basic_summary": basic_summary,
        "appendix_statistics": eval_data_split.get_appendix_statistics(include_dataset=include_dataset),
    }

    out_path = results_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)

    logging.getLogger(__name__).info("Wrote appendix statistics to %s", out_path.as_posix())
    return out_path


def get_results_file_prefix(model_name: str) -> str:
    """Get the prefix for the results file."""
    curr_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    sanitized_model_name = sanitize_name(model_name, omit_org=True)
    return f"{curr_timestamp}_{sanitized_model_name}"


def sample_eval_points_by_user_id(
    all_eval_points,
    n_eval_users: int,
    seed: int,
):
    """Sample a stable subset of per-user evaluation points.

    This helper is designed for ensembling workflows where multiple model runs
    must evaluate *exactly* the same set of users. It makes sampling robust to
    upstream ordering differences by sorting evaluation points by user_id
    before applying a seeded random choice.

    Parameters
    ----------
    all_eval_points : Sequence[Any]
        Collection of per-user evaluation points. Each point is expected to
        expose ``.user_profile.get_user_id()``.
    n_eval_users : int
        Number of users to sample (without replacement).
    seed : int
        Random seed controlling the subset selection.

    Returns
    -------
    list[Any]
        Sampled evaluation points in a stable order.
    """
    if n_eval_users is None:
        return list(all_eval_points)

    all_eval_points_list = list(all_eval_points)
    all_eval_points_list = sorted(
        all_eval_points_list,
        key=lambda pt: pt.user_profile.get_user_id(),
    )

    if n_eval_users > len(all_eval_points_list):
        return all_eval_points_list

    rng = np.random.RandomState(seed)
    indices = rng.choice(len(all_eval_points_list), size=n_eval_users, replace=False)
    indices.sort()
    return [all_eval_points_list[i] for i in indices]


def validate_train_pairs_for_split(
    train_eval_points_path: str | Path | None,
    eval_split: str | None,
) -> None:
    """Guard against training-data leaks in the supervised-tabular model.

    The supervised-tabular ``train_eval_points_path`` must point at a
    *training-pairs* file, never at the held-out *eval-points* file, and a
    **validation** run must train on profile-only pairs so that the held-out
    validation interactions it is scored on are not also used as training
    positives (which silently inflates validation NDCG@10 and corrupts model
    selection).

    Rules (raise ``ValueError`` on violation):

    - Any split: the basename must not start with ``eval-points`` — that file
      *is* the held-out evaluation set and must never be a training input.
    - ``eval_split == "validation"``: the basename must contain
      ``profile-only`` (i.e. ``val_pairs_<strat>_<ratio>_profile-only.pkl``).
      Eval-inclusive ``val_pairs_*`` and ``val_test_pairs_*`` files both carry
      validation users' held-out interactions as positives and so leak into
      selection.

    A non-leaking but suboptimal test configuration (e.g. a test run training
    on val-only pairs instead of ``val_test_pairs_*``) is allowed through with
    a warning rather than an error.

    ``eval_split is None`` disables the check (callers that do not run a
    train/eval split, e.g. profile-generation utilities).
    """
    if train_eval_points_path is None or eval_split is None:
        return

    basename = Path(train_eval_points_path).name

    if basename.startswith("eval-points"):
        raise ValueError(
            "Supervised-tabular training data leak: "
            f"train_eval_points_path={basename!r} points at the held-out "
            "EVAL-POINTS file. Training on it leaks the evaluation targets. "
            "Use a training-pairs file (val_pairs_*_profile-only.pkl for "
            "validation, val_test_pairs_*.pkl for test)."
        )

    if eval_split == "validation":
        if "profile-only" not in basename:
            raise ValueError(
                "Validation training data leak: a validation run must "
                "train on profile-only pairs, but train_eval_points_path="
                f"{basename!r} includes held-out evaluation interactions as "
                "positives. Use val_pairs_<strat>_<ratio>_profile-only.pkl."
            )
    elif eval_split == "test":
        if not basename.startswith("val_test_pairs"):
            logging.warning(
                "Test run trains on %r rather than a val_test_pairs_*.pkl "
                "file; this is not a leak, but the selected test model is "
                "expected to train on all validation-user interactions plus "
                "test-user profile interactions (val_test_pairs_*).",
                basename,
            )


def _refuse_model_seed(model_seed: int | None, model_name: str) -> None:
    """Raise if ``model_seed`` was given for a model that takes no fit seed (it would be ignored silently)."""
    if model_seed is not None:
        raise ValueError(
            f"model_seed={model_seed} was given, but model {model_name!r} takes no fit seed and would ignore it "
            "(model_seed applies to the CF, tabular, supervised-tabular and random baselines)"
        )


def resolve_baseline_classifier(
    model_name: str,
    seed: int = 42,
    eval_split: str | None = None,
    model_seed: int | None = None,
    **model_kwargs,
) -> BaseClassifier:
    """Create and return the appropriate classifier based on model name.

    Parameters
    ----------
    model_name : str
        Name of the model to use
    batch_size : int
        Batch size for processing
    seed : int
        Random seed for reproducibility
    eval_split : {"test", "validation"}, optional
        The evaluation split this classifier is being built for. When given,
        supervised-tabular training data is validated against the split to
        guard against training-data leaks (see
        ``validate_train_pairs_for_split``). ``None`` skips the check.
    model_seed : int, optional
        Eval param ``model_seed``: the seed of the model's fit, while ``seed`` stays the data split's. Only for the
        models that take a seed (CF, tabular, supervised tabular, random); a ``ValueError`` for any other model,
        LLMs included, which would ignore it.

    Returns
    -------
    classifier
        The initialized classifier instance
    """
    if "baseline" not in model_name:
        _refuse_model_seed(model_seed, model_name)
        return None

    if model_name == "supervised_tabular_baseline":
        validate_train_pairs_for_split(
            model_kwargs.get("train_eval_points_path"), eval_split
        )

    # Popularity baselines (review count, average rating, oracle variants)
    model_obj = PopularityClassifier.construct_from_baseline_name(model_name, **model_kwargs)
    if model_obj is not None:
        _refuse_model_seed(model_seed, model_name)
        return model_obj
    seed = seed if model_seed is None else model_seed

    # Collaborative filtering baseline
    if model_name == "collaborative_filtering_baseline":
        return CollaborativeFilteringClassifier(seed=seed, **model_kwargs)

    # Tabular features baseline
    if model_name in {"tabular_baseline", "tabular_features_baseline"}:
        return TabularClassifier.construct_from_files(seed=seed, **model_kwargs)

    # Supervised tabular baseline
    if model_name == "supervised_tabular_baseline":
        return SupervisedTabularClassifier.construct_from_files(seed=seed, **model_kwargs)

    # Random baseline
    if "random_baseline" in model_name:
        return RandomClassifier(seed=seed, **model_kwargs)

    raise ValueError(f"Unknown baseline model: '{model_name}'")
