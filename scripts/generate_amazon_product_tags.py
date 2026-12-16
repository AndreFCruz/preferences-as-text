#!/usr/bin/env python3
"""Generate product tags for Amazon products using sentence transformers.

This script retrieves products interacted with by eval users who have profiles in the
user_profiles JSON file, and associates them with a pre-set list of product tags using
sentence-transformers.
"""
import json
import logging
from typing import Any
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm
from dotenv import load_dotenv

from llms_for_md.utils import setup_log_file
from llms_for_md.llm_utils import load_sentence_transformer_model
from llms_for_md.amazon_data.schema import AmazonProduct
from llms_for_md.amazon_data.user import AmazonUser
from llms_for_md.amazon_data.prompts import PRODUCT_TAGS_QUERY_PROMPT

from utils.commons import (
    get_results_file_prefix,
    maybe_copy_cache_dir_to_tmp,
    maybe_copy_db_to_tmp,
    sanitize_name,
)
from utils.commons_amazon import (
    setup_amazon_arg_parser,
    construct_eval_data_split,
    AMAZON_USER_PROFILES_DIR,
)
from utils.serialized_user_profiles import SerializedUserProfiles


def match_products_to_tags(
    *,
    products: dict[str, AmazonProduct],
    product_tags: list[str],
    model_name_or_path: str,
    top_k_tags: int = 10,
    batch_size: int = 100,
    cache_dir: Path | None = None,
) -> dict[str, list[str]]:
    """Compute tags for products.

    Returns
    -------
    dict[str, list[str]]
        Mapping of product IDs to lists of product tags.
    """

    # Load sentence transformer model
    model = load_sentence_transformer_model(model_name_or_path, cache_dir=cache_dir)

    # Generate product descriptions and embeddings
    logging.info("Generating product descriptions and embeddings...")

    product_ids = list(products.keys())
    product_embeddings: list[np.ndarray] = []

    for i in tqdm(range(0, len(product_ids), batch_size), desc="Generating product embeddings"):
        batch_ids = product_ids[i:i + batch_size]

        # Get product descriptions
        batch_descriptions: list[str] = [
            products[product_id].describe(
                concise=True,
                max_reviews=3,
            )
            for product_id in batch_ids
        ]

        # Generate embeddings for product descriptions
        product_embeddings.extend(
            model.encode(
                batch_descriptions,
                prompt=PRODUCT_TAGS_QUERY_PROMPT,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        )

    product_embeddings = np.vstack(product_embeddings)

    # Generate embeddings for product tags
    # NOTE: According to the Qwen3 paper, only queries require a prompt.
    # i.e., use prompt for the product descriptions (queries), but not for the tags (documents).
    logging.info("Generating embeddings for product tags...")
    tag_embeddings = model.encode(
        product_tags,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    assert product_embeddings.shape[1] == tag_embeddings.shape[1]

    # Compute cosine similarities between products and tags
    logging.info("Computing cosine similarities...")
    similarities = model.similarity(product_embeddings, tag_embeddings)

    # Generate product tags based on similarity scores
    logging.info("Assigning tags to products...")
    product_tags_results: dict[str, list[str]] = {}

    for idx, product_id in tqdm(enumerate(product_ids), desc="Assigning tags"):
        product_similarities = similarities[idx]

        # Get top-k tags based on similarity scores
        top_tag_indices = np.argsort(product_similarities)[-top_k_tags:]
        product_tags_results[product_id] = [product_tags[idx] for idx in top_tag_indices]

    return product_tags_results


def generate_amazon_product_tags(
    *,
    model_name_or_path: str,
    db_path: Path,
    category: str | None,
    test_frac: float,
    validation_frac: float,
    eval_split: str,
    results_dir: Path,
    user_profiles_dir: Path,
    batch_size: int,
    seed: int,
    eval_params: dict[str, Any] = {},
    top_k_tags: int = 10,
    cache_dir: Path | None = None,
    log_level: str = "WARNING",
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
    profile_model_name: str | None = None,
) -> dict[str, Any]:
    """Generate product tags for products interacted with by eval users with profiles.

    Parameters
    ----------
    model_name_or_path : str
        Name or path of the sentence transformer model.
    db_path : Path
        Path to the Amazon DuckDB database.
    category : str | None
        Amazon category filter (exact match, case-insensitive).
    test_frac : float
        Fraction of users to use for the test set.
    validation_frac : float
        Fraction of users to use for the validation set.
    eval_split : str
        Which split's users to use ("test" or "validation").
    results_dir : Path
        Directory to save results.
    user_profiles_dir : Path
        Directory containing serialized user profiles.
    batch_size : int
        Batch size for processing.
    seed : int
        Random seed for reproducibility.
    eval_params : dict[str, Any], optional
        Additional evaluation parameters.
    top_k_tags : int, optional
        Number of top tags to assign to each product.
    cache_dir : Path | None, optional
        Directory to cache local models in.
    log_level : str, optional
        Logging level for the console. Defaults to "WARNING".
    n_test_users : int | None, optional
        Exact number of test users to select. Overrides ``test_frac``.
    n_validation_users : int | None, optional
        Exact number of validation users to select. Overrides ``validation_frac``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing product tags and metadata.
    """
    # Parse results directory
    results_dir = Path(results_dir or ".")
    results_file_prefix = f"{get_results_file_prefix(model_name_or_path)}_{eval_split}"

    # Set-up root logger to save all logs to a file
    LOG_FILE = results_dir / f"{results_file_prefix}_amazon_product_tags.log"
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

    # Construct evaluation data split
    logging.info("Constructing evaluation data split...")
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
    eval_data_split.initialize_users_split()

    # Locate and load user profiles
    profiles_model = profile_model_name if profile_model_name else model_name_or_path
    user_profiles_path = SerializedUserProfiles.get_user_profiles_file_path(
        user_profiles_dir=user_profiles_dir,
        eval_data_split=eval_data_split,
        model_name=profiles_model,
        eval_split=eval_split,
    )
    serialized_profiles = SerializedUserProfiles(user_profiles_path)
    assert serialized_profiles.load(), f"Failed to load serialized profiles from {user_profiles_path}"

    if eval_split == "test":
        users_source = eval_data_split.test_users
        serialized_profiles.apply_to_users(eval_data_split.test_users)
        serialized_profiles.apply_to_users(eval_data_split.test_users_profile_data)
        serialized_profiles.apply_to_users(eval_data_split.test_users_eval_data)
    elif eval_split == "validation":
        users_source = eval_data_split.val_users
        serialized_profiles.apply_to_users(eval_data_split.val_users)
        serialized_profiles.apply_to_users(eval_data_split.val_users_profile_data)
        serialized_profiles.apply_to_users(eval_data_split.val_users_eval_data)
    else:
        raise ValueError(f"Invalid eval split: {eval_split}")

    # Filter eval users to only include those with profiles
    users_with_profiles: dict[str, AmazonUser] = {
        user.get_user_id(): user
        for user in users_source
        if user.text_profile is not None and len(user.text_profile.strip()) > 0
    }

    print(
        f"Found {len(users_with_profiles)} {eval_split} users with profiles out of "
        f"{len(users_source)} total {eval_split} users."
    )

    # Get possible product tags from users profiles
    product_tags: list[str] = list({
        tag
        for user in users_with_profiles.values()
        for tag in (user.tags or [])
    })

    if not users_with_profiles:
        raise ValueError("No eval users found with profiles. Make sure the user profiles file is valid.")

    # Extract products to tag.
    # Use ALL items in the DB to avoid a coverage leak: if only eval-user items
    # are tagged, the TabularClassifier can trivially distinguish positive
    # (always tagged) from negative (mostly untagged) items.
    logging.info("Extracting ALL products from the database...")
    all_products: dict[str, AmazonProduct] = {
        item.get_item_id(): item
        for item in eval_data_split.db.items
    }
    print(f"Found {len(all_products)} total products in the database")

    if not all_products:
        raise ValueError("No products found for users with profiles")

    # Compute product tags
    # product_tags_results is a mapping of (product_id) -> [list of product tags]
    product_tags_results: dict[str, list[str]] = match_products_to_tags(
        products=all_products,
        product_tags=product_tags,
        model_name_or_path=model_name_or_path,
        top_k_tags=top_k_tags,
        batch_size=batch_size,
        cache_dir=cache_dir,
    )

    # Prepare results dictionary
    results = {
        "metadata": {
            "embedding_model": model_name_or_path,
            "num_products": len(all_products),
            "num_users_with_profiles": len(users_with_profiles),
            "product_tags_available": product_tags,
            "top_k_tags": top_k_tags,
            "seed": seed,
            "eval_params": eval_params,
            "user_profiles_path": str(user_profiles_path),
            "eval_split": eval_split,
            "category": category,
        },
        "product_tags": product_tags_results,
    }

    # Save results data to JSON file
    results_file_path = results_dir / f"{results_file_prefix}_product_tags.json"
    with open(results_file_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to: {results_file_path}")

    # Save product tags to JSON file - use `user_profiles_path` as directory anchor!
    data_file_dir = user_profiles_path.parent / user_profiles_path.stem
    data_file_dir.mkdir(parents=True, exist_ok=True)

    sanitized_model_name = sanitize_name(model_name_or_path)
    data_file_path = data_file_dir / f"product_to_tags.{sanitized_model_name}.{eval_split}.json"
    with open(data_file_path, 'w') as f:
        json.dump(product_tags_results, f, indent=2)

    print(f"Saved product tags to: {data_file_path}")
    print(
        f"Successfully generated tags for {len(all_products)} products, from "
        f"{len(users_with_profiles)} {eval_split} users with profiles.")

    return results


def main():
    """Main entry point for command line execution."""
    # Parse command line arguments
    parser = setup_amazon_arg_parser()

    # Set default model name (used for product and tag embeddings)
    parser.set_defaults(model_name="Qwen/Qwen3-Embedding-8B")

    parser.add_argument(
        "--top-k-tags",
        type=int,
        default=5,
        help="Number of top tags to assign to each product (default: 5)"
    )

    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )

    parser.add_argument(
        "--user-profiles-dir",
        type=Path,
        default=AMAZON_USER_PROFILES_DIR,
        help="Directory containing serialized user profiles (default: %(default)s)",
    )

    parser.add_argument(
        "--profile-model-name",
        type=str,
        default=None,
        help="Model name used to generate user profiles (for profile path resolution). "
             "If not provided, uses --model-name.",
    )

    # Add eval split argument
    parser.add_argument(
        "--eval-split",
        type=str,
        choices=["test", "validation"],
        default="test",
        help="Which split's users to use for product tags generation (default: test)",
    )

    # Parse arguments
    args = parser.parse_args()
    if args.eval_param:
        print(f"Evaluation parameters: {args.eval_param}")

    args.db_path = maybe_copy_db_to_tmp(args.db_path, use_tmp_dir=args.use_tmp_dir)

    cache_dir = args.cache_dir
    if cache_dir is not None:
        cache_dir = maybe_copy_cache_dir_to_tmp(cache_dir, use_tmp_dir=args.use_tmp_dir)

    # Resolve model name or path
    from llms_for_md.llm_utils import resolve_model_name_or_path
    model_name_or_path = resolve_model_name_or_path(args.model_name, models_dir=args.models_dir)

    # Run product tags generation with command line arguments
    generate_amazon_product_tags(
        model_name_or_path=model_name_or_path,
        db_path=args.db_path,
        category=args.category,
        test_frac=args.test_frac,
        validation_frac=args.validation_frac,
        eval_split=args.eval_split,
        results_dir=args.results_dir,
        user_profiles_dir=args.user_profiles_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        eval_params=args.eval_param,
        top_k_tags=args.top_k_tags,
        cache_dir=cache_dir,
        log_level=args.log_level,
        n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users,
        profile_model_name=args.profile_model_name,
    )


if __name__ == "__main__":
    main()
