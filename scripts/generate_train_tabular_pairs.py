#!/usr/bin/env python3
"""Generate training pairs for the supervised tabular model.

Creates labeled (user, item) pairs as ``list[UserInteractionsEvalPoint]``
pickles, compatible with the supervised tabular classifier's training input.

Supports three user sources (``--user-source``):
- ``train``: all interactions from train users.
- ``validation``: validation users; profile+eval interactions by default,
  or profile-only with ``--no-eval-interactions``.
- ``validation_test``: ALL validation interactions (profile+eval) combined
  with test users' PROFILE-only interactions. Requires
  ``--test-user-profiles-path``. This maximises training data for test-split
  evaluation without leaking test eval interactions.

The script runs without LLM calls. The job files specify the sampling
strategy, negative-to-positive ratio and split-specific exclusions.

Usage
-----
    python scripts/generate_train_tabular_pairs.py \
        --dataset-type goodreads \
        --db-path "$LLMS_FOR_MD_DB_DIR/goodreads/goodreads.db" \
        --interactions-table reviews_and_interactions_mystery_thriller_crime \
        --books-table books_mystery_thriller_crime \
        --train-user-profiles-path results/train_profiles/train_user_profiles.json \
        --output-path data/goodreads/train_pairs/train_pairs_pw_4x.pkl \
        --neg-pos-ratio 4.0 \
        --sampling-strategy popularity_weighted \
        --seed 123 --use-tmp-dir
"""
from __future__ import annotations

import logging
import math
import pickle
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np

from llms_for_md.generic_data import UserType
from llms_for_md.eval_data import UserInteractionsEvalPoint

from utils.commons import maybe_copy_db_to_tmp
from utils.serialized_user_profiles import SerializedUserProfiles


def _sha256_of_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_amazon_pairs_sidecar(args, *, n_eval_points: int) -> Path:
    """Write ``<pairs>.meta.json``: the profile files (with sha256) and parser version the pairs were built from."""
    import json

    from llms_for_md.amazon_data.integrity import AMAZON_PRODUCT_PARSER_VERSION

    profiles = {}
    for key in ("train_user_profiles_path", "test_user_profiles_path"):
        path = getattr(args, key, None)
        if path is not None and Path(path).is_file():
            profiles[key] = {"path": Path(path).as_posix(), "sha256": _sha256_of_file(Path(path))}
    excluded_paths = getattr(args, "exclude_eval_candidates_path", None)
    sidecar = args.output_path.with_name(args.output_path.name + ".meta.json")
    sidecar.write_text(json.dumps({
        "pairs_file": args.output_path.name,
        "n_eval_points": n_eval_points,
        "amazon_product_parser_version": AMAZON_PRODUCT_PARSER_VERSION,
        "category": args.category,
        "user_source": args.user_source,
        "sampling_strategy": args.sampling_strategy,
        "neg_pos_ratio": args.neg_pos_ratio,
        "seed": args.seed,
        "profiles": profiles,
        **({"exclude_eval_candidates": [{"path": Path(path).as_posix(), "sha256": _sha256_of_file(Path(path))}
                                        for path in excluded_paths]} if excluded_paths else {}),
    }, indent=2) + "\n")
    return sidecar


def _setup_arg_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Generate training pairs for the supervised tabular model",
    )
    parser.add_argument(
        "--dataset-type", type=str, choices=["goodreads", "amazon"],
        required=True, help="Which dataset backend to use",
    )
    parser.add_argument("--db-path", type=str, required=True, help="Path to the database")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--use-tmp-dir", action="store_true", help="Copy DB to /tmp first")
    parser.add_argument("--log-level", default="WARNING", help="Logging level")

    # Training data config
    parser.add_argument(
        "--train-user-profiles-path", type=Path, required=True,
        help="Path to the generated user profiles for training",
    )
    parser.add_argument(
        "--output-path", type=Path, required=True,
        help="Output pickle path for training eval points",
    )
    parser.add_argument(
        "--neg-pos-ratio", type=float, default=4.0,
        help="Number of negative samples per positive (default 4.0)",
    )
    parser.add_argument(
        "--sampling-strategy", type=str, default="popularity_weighted",
        choices=["random", "popularity_weighted", "popularity_stratified"],
        help="Negative sampling strategy (default: popularity_weighted)",
    )
    parser.add_argument(
        "--popularity-weighted-temperature", type=float, default=1.2,
        help="Temperature for popularity-weighted sampling (default 1.2)",
    )

    # Eval split params (must match eval scripts for consistent splits)
    parser.add_argument("--test-frac", type=float, default=0.01)
    parser.add_argument("--validation-frac", type=float, default=0.01)
    parser.add_argument("--n-test-users", type=int, default=None)
    parser.add_argument("--n-validation-users", type=int, default=None)
    parser.add_argument(
        "--eval-param", "--eval-params", type=lambda s: s.split("=", 1), nargs="+", action="extend", default=[],
        dest="eval_param_pairs",
        help="Eval params as KEY=VALUE (repeatable)",
    )

    # User source
    parser.add_argument(
        "--user-source", type=str, default="train",
        choices=["train", "validation", "validation_test"],
        help="Which user pool to draw from: 'train' (FULL users, all interactions), "
             "'validation' (PROFILE/EVAL split, profile+eval interactions as "
             "positives by default), or 'validation_test' (ALL validation "
             "interactions + test PROFILE-only interactions). Default: train",
    )
    parser.add_argument(
        "--no-eval-interactions",
        type=lambda s: s.lower() in ("true", "1", "yes"),
        nargs="?", const=True, default=False,
        help="When --user-source=validation, use only PROFILE interactions as "
             "positives (exclude EVAL interactions). Prevents data leakage when "
             "evaluating on the same validation users. Ignored for --user-source=train "
             "and --user-source=validation_test.",
    )
    parser.add_argument(
        "--test-user-profiles-path", type=Path, default=None,
        help="Path to test user profiles JSON. Required when "
             "--user-source=validation_test.",
    )

    parser.add_argument(
        "--exclude-eval-candidates-path", type=Path, nargs="+", default=None,
        help="Pickle files listing per-user exclusions for random or popularity-weighted sampling. "
             "Adds '_no-eval-candidates' to the generated filename.",
    )

    # Goodreads-specific
    parser.add_argument("--interactions-table", type=str, default=None)
    parser.add_argument("--users-table", type=str, default=None)
    parser.add_argument("--books-table", type=str, default="books")
    parser.add_argument("--authors-table", type=str, default="book_authors")

    # Results directory (used by submit_htcondor_jobs.py, not consumed here)
    parser.add_argument("--results-dir", type=str, default=None)

    # Amazon-specific
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Amazon only: replace an existing output pickle. By default an Amazon run refuses to overwrite one "
             "(pair file names carry no hash, so a second run would silently replace another run's training data). "
             "Goodreads outputs are always overwritten.",
    )

    return parser


def _parse_eval_params(pairs: list) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for pair in pairs:
        if isinstance(pair, list) and len(pair) == 2:
            key, val = pair
        elif isinstance(pair, str) and "=" in pair:
            key, val = pair.split("=", 1)
        else:
            continue
        if val in ("True", "true"):
            val = True
        elif val in ("False", "false"):
            val = False
        else:
            try:
                val = float(val)
                if val == int(val):
                    val = int(val)
            except (ValueError, TypeError):
                pass
        result[key] = val
    return result


def _construct_eval_data_split(args, eval_params):
    if args.dataset_type == "goodreads":
        from generate_goodreads_user_preferences import construct_eval_data_split
        return construct_eval_data_split(
            db_path=args.db_path,
            users_table=args.users_table,
            interactions_table=args.interactions_table,
            books_table=args.books_table,
            authors_table=args.authors_table,
            test_frac=args.test_frac,
            validation_frac=args.validation_frac,
            n_test_users=args.n_test_users,
            n_validation_users=args.n_validation_users,
            eval_params=eval_params,
            seed=args.seed,
        )
    elif args.dataset_type == "amazon":
        from utils.commons_amazon import construct_eval_data_split
        return construct_eval_data_split(
            db_path=args.db_path,
            test_frac=args.test_frac,
            validation_frac=args.validation_frac,
            n_test_users=args.n_test_users,
            n_validation_users=args.n_validation_users,
            eval_params=eval_params,
            seed=args.seed,
            category=args.category,
        )
    else:
        raise ValueError(f"Unknown dataset type: {args.dataset_type}")


def _get_item_popularity(item) -> float:
    """Heuristic popularity metric for negative sampling.

    Mirrors ``EvalDataSplit._get_item_popularity``.
    """
    for attr in ("popularity", "ratings_count", "rating_number", "rating_count",
                 "review_count", "num_reviews", "text_reviews_count"):
        value = getattr(item, attr, None)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def _sample_negatives(    # noqa: C901
    candidate_items: list,
    num_samples: int,
    strategy: str,
    rng: np.random.RandomState,
    temperature: float = 1.2,
) -> list:
    """Sample negative items using the specified strategy."""
    if num_samples <= 0:
        return []

    if len(candidate_items) <= num_samples:
        return list(candidate_items)

    if strategy == "random":
        indices = rng.choice(len(candidate_items), size=num_samples, replace=False)
        return [candidate_items[i] for i in indices]

    elif strategy == "popularity_weighted":
        weights = np.array(
            [_get_item_popularity(item) for item in candidate_items],
            dtype=np.float64,
        )
        eps = 1e-10
        if weights.sum() < eps:
            # Fallback to uniform if all popularities are zero
            indices = rng.choice(len(candidate_items), size=num_samples, replace=False)
            return [candidate_items[i] for i in indices]

        weights = np.exp(np.log(weights + eps) / max(temperature, eps))
        probs = weights / weights.sum()
        indices = rng.choice(len(candidate_items), size=num_samples, replace=False, p=probs)
        return [candidate_items[i] for i in indices]

    elif strategy == "popularity_stratified":
        popularities = np.array([_get_item_popularity(item) for item in candidate_items])
        n_bins = min(10, len(candidate_items))
        try:
            bin_edges = np.percentile(popularities, np.linspace(0, 100, n_bins + 1))
            bin_indices = np.digitize(popularities, bin_edges[1:-1])
        except (ValueError, IndexError):
            indices = rng.choice(len(candidate_items), size=num_samples, replace=False)
            return [candidate_items[i] for i in indices]

        samples_per_bin = max(1, num_samples // n_bins)
        sampled = []
        for b in range(n_bins):
            bin_mask = bin_indices == b
            bin_items = [candidate_items[i] for i, m in enumerate(bin_mask) if m]
            if not bin_items:
                continue
            n = min(samples_per_bin, len(bin_items))
            idx = rng.choice(len(bin_items), size=n, replace=False)
            sampled.extend(bin_items[i] for i in idx)

        # Fill remaining quota from any bin
        if len(sampled) < num_samples:
            remaining = num_samples - len(sampled)
            sampled_ids = {item.get_item_id() for item in sampled}
            leftover = [item for item in candidate_items if item.get_item_id() not in sampled_ids]
            if leftover:
                n_extra = min(remaining, len(leftover))
                idx = rng.choice(len(leftover), size=n_extra, replace=False)
                sampled.extend(leftover[i] for i in idx)
        return sampled[:num_samples]

    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")


def _load_eval_candidate_ids(paths: list[Path], known_user_ids: set[str]) -> dict[str, set[str]]:
    """Candidate item ids per user id (both as ``str``) from eval-points pickles.

    Raises if a file holds a user that no pairs are generated for (wrong file: the flag would silently do nothing).
    """
    from utils.serialized_eval_points import SerializedEvalPoints

    candidate_ids: dict[str, set[str]] = {}
    for path in paths:
        serialized = SerializedEvalPoints(path)
        if not serialized.load():
            raise FileNotFoundError(f"--exclude-eval-candidates-path does not exist: {path}")
        for point in serialized.data:
            candidate_ids.setdefault(str(point.user_profile.get_user_id()), set()).update(
                str(item.get_item_id()) for item in point.items
            )
    unknown = set(candidate_ids) - known_user_ids
    if unknown:
        raise ValueError(
            f"--exclude-eval-candidates-path: {len(unknown)} of {len(candidate_ids)} eval-point users are not "
            "among the users that pairs are generated for (eval points of another split or dataset?)"
        )
    return candidate_ids


def _replace_excluded(
    sampled: list,
    pool: list,
    excluded_ids: set[str],
    strategy: str,
    rng: np.random.RandomState,
    temperature: float = 1.2,
) -> list:
    """Replace the sampled negatives whose id is in ``excluded_ids`` by fresh draws from the rest of ``pool``.

    ``rng`` must not be the main sampling RNG: leaving that stream untouched keeps every other pair of the
    output identical to a run without the exclusion. A hit that cannot be replaced (pool exhausted) is dropped.
    ``strategy`` is ``random`` or ``popularity_weighted``; a ``popularity_stratified`` replacement would be drawn
    from the lowest popularity bins, so ``main`` refuses that combination and so does this function.
    """
    if strategy == "popularity_stratified":
        raise ValueError("_replace_excluded does not support the popularity_stratified strategy")
    hits = [i for i, item in enumerate(sampled) if str(item.get_item_id()) in excluded_ids]
    if not hits:
        return sampled
    taken = excluded_ids | {str(item.get_item_id()) for item in sampled}
    rest = [item for item in pool if str(item.get_item_id()) not in taken]
    fresh = _sample_negatives(rest, len(hits), strategy, rng, temperature)
    out = list(sampled)
    for i, item in zip(hits, fresh):
        out[i] = item
    unreplaced = set(hits[len(fresh):])
    return [item for i, item in enumerate(out) if i not in unreplaced]


def main():    # noqa: C901
    parser = _setup_arg_parser()
    args = parser.parse_args()
    if args.exclude_eval_candidates_path and args.sampling_strategy == "popularity_stratified":
        parser.error("--exclude-eval-candidates-path does not support --sampling-strategy popularity_stratified: "
                     "the replacement draw is not stratified (it would favour the least popular items). "
                     "Use random or popularity_weighted.")

    eval_params = _parse_eval_params(args.eval_param_pairs)
    rng = np.random.RandomState(args.seed)

    logging.basicConfig(level=getattr(logging, args.log_level))

    # Resolve DB path
    if args.dataset_type == "goodreads":
        from utils.commons_goodreads import parse_db_path
        args.db_path = parse_db_path(args.db_path)
    elif args.dataset_type == "amazon":
        from utils.commons_amazon import parse_db_path
        args.db_path = parse_db_path(args.db_path)

    args.db_path = maybe_copy_db_to_tmp(args.db_path, use_tmp_dir=args.use_tmp_dir)

    # Build eval data split (same params → same user split)
    print("Constructing eval data split...")
    eval_data_split = _construct_eval_data_split(args, eval_params)
    eval_data_split.initialize_users_split()

    # Load and apply user profiles
    print(f"Loading user profiles from {args.train_user_profiles_path}...")
    serialized_profiles = SerializedUserProfiles(args.train_user_profiles_path)
    if not serialized_profiles.load():
        raise FileNotFoundError(f"Could not load profiles from {args.train_user_profiles_path}")

    # For validation_test, also load test profiles
    serialized_test_profiles = None
    if args.user_source == "validation_test":
        if args.test_user_profiles_path is None:
            raise ValueError("--test-user-profiles-path is required when --user-source=validation_test")
        if args.no_eval_interactions:
            print("NOTE: --no-eval-interactions is ignored for --user-source=validation_test "
                  "(validation uses ALL interactions, test uses PROFILE-only by design)")
        print(f"Loading test user profiles from {args.test_user_profiles_path}...")
        serialized_test_profiles = SerializedUserProfiles(args.test_user_profiles_path)
        if not serialized_test_profiles.load():
            raise FileNotFoundError(f"Could not load test profiles from {args.test_user_profiles_path}")

    # Select user pool based on --user-source
    # Each entry in user_specs is (profile_user, eval_user_or_None, use_eval_interactions)
    # where profile_user has PROFILE interactions and eval_user has EVAL interactions.
    user_specs: list[tuple] = []

    if args.user_source == "train":
        source_users = list(eval_data_split.train_users)
        serialized_profiles.apply_to_users(source_users)
        profiled = [u for u in source_users if u.text_profile is not None and u.tags]
        for u in profiled:
            user_specs.append((u, None, False))
        print(f"Train users with profiles: {len(profiled)} / {len(source_users)}")

    elif args.user_source == "validation":
        # Validation users are split into PROFILE (text reviews) and EVAL (held-out ratings).
        serialized_profiles.apply_to_users(eval_data_split.val_users)
        serialized_profiles.apply_to_users(eval_data_split.val_users_profile_data)
        serialized_profiles.apply_to_users(eval_data_split.val_users_eval_data)
        source_users = list(eval_data_split.val_users_profile_data)
        serialized_profiles.apply_to_users(source_users)
        use_eval = not args.no_eval_interactions
        if args.no_eval_interactions:
            print("NOTE: --no-eval-interactions set, using only PROFILE interactions as positives")
        eval_user_map = {}
        if use_eval:
            for eu in eval_data_split.val_users_eval_data:
                eval_user_map[eu.get_user_id()] = eu
        profiled = [u for u in source_users if u.text_profile is not None and u.tags]
        for u in profiled:
            user_specs.append((u, eval_user_map.get(u.get_user_id()), use_eval))
        print(f"Validation users with profiles: {len(profiled)} / {len(source_users)}")

    elif args.user_source == "validation_test":
        # Validation: ALL interactions (profile + eval)
        serialized_profiles.apply_to_users(eval_data_split.val_users)
        serialized_profiles.apply_to_users(eval_data_split.val_users_profile_data)
        serialized_profiles.apply_to_users(eval_data_split.val_users_eval_data)
        val_source = list(eval_data_split.val_users_profile_data)
        serialized_profiles.apply_to_users(val_source)
        val_eval_map = {eu.get_user_id(): eu for eu in eval_data_split.val_users_eval_data}
        val_profiled = [u for u in val_source if u.text_profile is not None and u.tags]
        for u in val_profiled:
            user_specs.append((u, val_eval_map.get(u.get_user_id()), True))
        print(f"Validation users with profiles: {len(val_profiled)} / {len(val_source)}")

        # Test: PROFILE interactions only (eval interactions are withheld)
        serialized_test_profiles.apply_to_users(eval_data_split.test_users)
        serialized_test_profiles.apply_to_users(eval_data_split.test_users_profile_data)
        serialized_test_profiles.apply_to_users(eval_data_split.test_users_eval_data)
        test_source = list(eval_data_split.test_users_profile_data)
        serialized_test_profiles.apply_to_users(test_source)
        test_profiled = [u for u in test_source if u.text_profile is not None and u.tags]
        for u in test_profiled:
            user_specs.append((u, None, False))
        print(f"Test users with profiles (profile-only): {len(test_profiled)} / {len(test_source)}")
        print(f"Total combined users: {len(user_specs)}")

    else:
        raise ValueError(f"Unknown user source: {args.user_source}")

    if not user_specs:
        raise ValueError(f"No {args.user_source} users have profiles.")

    eval_candidate_ids: dict[str, set[str]] = {}
    replacement_rng = np.random.RandomState(args.seed + 1)  # not `rng`: see _replace_excluded
    n_replaced = 0
    if args.exclude_eval_candidates_path:
        eval_candidate_ids = _load_eval_candidate_ids(
            args.exclude_eval_candidates_path, {str(user.get_user_id()) for user, _, _ in user_specs},
        )

    # Build item index for negative sampling
    all_items = eval_data_split.db.items
    print(f"Total items in DB: {len(all_items)}")

    # Build eval_user_map for negative exclusion: we always need to exclude
    # ALL of a user's interactions (profile + eval) from negatives, even when
    # only profile interactions are used as positives.
    all_eval_user_map = {}
    for eu in eval_data_split.val_users_eval_data:
        all_eval_user_map[eu.get_user_id()] = eu
    for eu in eval_data_split.test_users_eval_data:
        all_eval_user_map[eu.get_user_id()] = eu

    # Generate training pairs
    eval_points = []
    total_positives = 0
    total_negatives = 0

    for user, eval_user, use_eval_interactions in user_specs:
        # Determine which interactions to use as positives
        if use_eval_interactions and eval_user is not None:
            # Use ALL interactions (profile + eval) as positives
            pos_interactions = (
                user.get_interactions_sorted()
                + eval_user.get_interactions_sorted()
            )
        else:
            pos_interactions = user.get_interactions_sorted()

        # For negative exclusion, always exclude ALL interactions (profile + eval)
        eval_user_for_exclusion = all_eval_user_map.get(user.get_user_id())
        if eval_user_for_exclusion is not None:
            all_user_interactions = (
                user.get_interactions_sorted()
                + eval_user_for_exclusion.get_interactions_sorted()
            )
        else:
            all_user_interactions = user.get_interactions_sorted()

        if not pos_interactions:
            continue

        # Resolve positive items
        positive_items = []
        for inter in pos_interactions:
            item_id = inter.get_item_id()
            if item_id is not None:
                item = eval_data_split.db.items_map.get(item_id)
                if item is not None:
                    positive_items.append(item)

        if not positive_items:
            continue

        # Compute number of negatives
        num_negatives = max(1, math.ceil(len(positive_items) * args.neg_pos_ratio))

        # Exclude all items the user interacted with (profile + eval)
        user_item_ids = {
            inter.get_item_id() for inter in all_user_interactions
            if inter.get_item_id() is not None
        }
        candidate_negatives = [
            item for item in all_items
            if item.get_item_id() not in user_item_ids
        ]

        # Sample negatives
        negative_items = _sample_negatives(
            candidate_items=candidate_negatives,
            num_samples=num_negatives,
            strategy=args.sampling_strategy,
            rng=rng,
            temperature=args.popularity_weighted_temperature,
        )
        excluded_ids = eval_candidate_ids.get(str(user.get_user_id()))
        if excluded_ids:
            n_replaced += sum(str(item.get_item_id()) in excluded_ids for item in negative_items)
            negative_items = _replace_excluded(
                negative_items, candidate_negatives, excluded_ids, args.sampling_strategy, replacement_rng,
                args.popularity_weighted_temperature,
            )

        # Combine and shuffle
        items = positive_items + negative_items
        labels = [1] * len(positive_items) + [0] * len(negative_items)

        pairs = list(zip(items, labels))
        rng.shuffle(pairs)
        items, labels = zip(*pairs)
        items = list(items)
        labels = list(labels)

        # Set user type to PROFILE for UserInteractionsEvalPoint compatibility
        user._user_type = UserType.PROFILE

        eval_point = UserInteractionsEvalPoint(
            user_profile=user,
            items=items,
            labels=labels,
            prompting_params=eval_data_split.prompting_params,
        )
        eval_points.append(eval_point)

        total_positives += len(positive_items)
        total_negatives += len(negative_items)

    # Auto-construct filename when output_path is a directory (no .pkl extension)
    if args.output_path.suffix != '.pkl':
        prefix_map = {"train": "train", "validation": "val", "validation_test": "val_test"}
        prefix = prefix_map[args.user_source]
        ratio = args.neg_pos_ratio
        ratio_str = f"{int(ratio)}x" if ratio == int(ratio) else f"{ratio}x"
        suffix = "_profile-only" if (args.no_eval_interactions and args.user_source == "validation") else ""
        suffix += "_no-eval-candidates" if args.exclude_eval_candidates_path else ""
        filename = f"{prefix}_pairs_{args.sampling_strategy}_{ratio_str}{suffix}.pkl"
        args.output_path = args.output_path / filename

    # Save
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    # Amazon: never replace an existing pairs file unless asked to ("xb" raises FileExistsError), and record what
    # the pairs were built from. Goodreads: unchanged ("wb").
    refuse_existing = args.dataset_type == "amazon" and not args.overwrite
    with open(args.output_path, "xb" if refuse_existing else "wb") as f:
        pickle.dump(eval_points, f)
    if args.dataset_type == "amazon":
        _write_amazon_pairs_sidecar(args, n_eval_points=len(eval_points))

    print(f"\nSaved {len(eval_points)} training eval points to {args.output_path}")
    print(f"  Total positives: {total_positives}")
    print(f"  Total negatives: {total_negatives}")
    if total_positives > 0:
        print(f"  Actual neg:pos ratio: {total_negatives / total_positives:.2f}")
    print(f"  Avg items per user: {(total_positives + total_negatives) / max(len(eval_points), 1):.1f}")
    print(f"  Sampling strategy: {args.sampling_strategy}")
    if args.exclude_eval_candidates_path:
        print(f"  Eval candidates of {len(eval_candidate_ids)} users excluded: {n_replaced} sampled negatives replaced")


if __name__ == "__main__":
    main()
