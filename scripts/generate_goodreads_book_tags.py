#!/usr/bin/env python3
"""Generate book tags for Goodreads books using sentence transformers.

This script retrieves ALL books from the database genre table and associates them
with a pre-set list of book tags using sentence-transformers. Tags are generated
for all books (not just eval-user books) to avoid a coverage leak where tag
presence alone could discriminate positive from negative items.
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
from llms_for_md.goodreads_data.schema import Book
from llms_for_md.goodreads_data.user import User
from llms_for_md.goodreads_data.prompts import BOOK_TAGS_QUERY_PROMPT

from utils.commons import (
    get_results_file_prefix,
    maybe_copy_cache_dir_to_tmp,
    maybe_copy_db_to_tmp,
    sanitize_name,
)
from utils.commons_goodreads import setup_goodreads_arg_parser

from generate_goodreads_user_preferences import construct_eval_data_split
from utils.serialized_user_profiles import SerializedUserProfiles


def match_books_to_tags(
    *,
    books: dict[str, Book],
    book_tags: list[str],
    model_name_or_path: str,
    top_k_tags: int = 10,
    batch_size: int = 100,
    cache_dir: Path | None = None,
) -> dict[str, list[str]]:
    """Compute tags for books.

    Returns
    -------
    dict[str, list[str]]
        Mapping of book IDs to lists of book tags.
    """

    # Load sentence transformer model
    model = load_sentence_transformer_model(model_name_or_path, cache_dir=cache_dir)

    # Generate book descriptions and embeddings
    logging.info("Generating book descriptions and embeddings...")

    book_ids = list(books.keys())
    book_embeddings: list[np.ndarray] = []

    for i in tqdm(range(0, len(book_ids), batch_size), desc="Generating book embeddings"):
        batch_ids = book_ids[i:i + batch_size]

        # Get book descriptions
        batch_descriptions: list[str] = [
            books[book_id].describe(
                max_reviews=5,
                concise=False,
                show_rating=False,
            )
            for book_id in batch_ids
        ]

        # Generate embeddings for book descriptions
        book_embeddings.extend(
            model.encode(
                batch_descriptions,
                prompt=BOOK_TAGS_QUERY_PROMPT,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        )

    book_embeddings = np.vstack(book_embeddings)

    # Generate embeddings for book tags
    # NOTE: According to the Qwen3 paper, only queries require a prompt.
    # i.e., use prompt for the book descriptions (queries), but not for the tags (documents).
    logging.info("Generating embeddings for book tags...")
    tag_embeddings = model.encode(
        book_tags,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    assert book_embeddings.shape[1] == tag_embeddings.shape[1]

    # Compute cosine similarities between books and tags
    logging.info("Computing cosine similarities...")
    similarities = model.similarity(book_embeddings, tag_embeddings)

    # Generate book tags based on similarity scores
    logging.info("Assigning tags to books...")
    book_tags_results: dict[str, list[str]] = {}

    for idx, book_id in tqdm(enumerate(book_ids), desc="Assigning tags"):
        book_similarities = similarities[idx]

        # Get top-k tags based on similarity scores
        top_tag_indices = np.argsort(book_similarities)[-top_k_tags:]
        book_tags_results[book_id] = [book_tags[idx] for idx in top_tag_indices]

    return book_tags_results


def generate_goodreads_book_tags(
    *,
    model_name_or_path: str,
    db_path: Path,
    users_table: str,
    interactions_table: str,
    books_table: str,
    authors_table: str,
    test_frac: float,
    validation_frac: float,
    eval_split: str,
    results_dir: Path,
    user_profiles_path: Path,
    batch_size: int,
    seed: int,
    eval_params: dict[str, Any] = {},
    top_k_tags: int = 10,
    cache_dir: Path | None = None,
    log_level: str = "WARNING",
    n_test_users: int | None = None,
    n_validation_users: int | None = None,
) -> dict[str, Any]:
    """Generate book tags for books read by test users with profiles.

    Parameters
    ----------
    db_path : Path
        Path to the database.
    users_table : str
        Name of the users table.
    interactions_table : str
        Name of the interactions table.
    books_table : str
        Name of the books table.
    authors_table : str
        Name of the authors table.
    test_frac : float
        Fraction of users to use for evaluation set.
    results_dir : Path
        Directory to save results.
    user_profiles_path : Path
        Path to serialized user profiles JSON file.
    batch_size : int
        Batch size for processing.
    seed : int
        Random seed for reproducibility.
    eval_params : dict[str, Any], optional
        Additional evaluation parameters.
    top_k_tags : int, optional
        Number of top tags to assign to each book.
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
        dictionary containing book tags and metadata.
    """
    # Parse results directory
    results_dir = Path(results_dir or ".")
    results_file_prefix = f"{get_results_file_prefix(model_name_or_path)}_{eval_split}"

    # Set-up root logger to save all logs to a file
    LOG_FILE = results_dir / f"{results_file_prefix}_goodreads_book_tags.log"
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
        users_table=users_table,
        interactions_table=interactions_table,
        books_table=books_table,
        authors_table=authors_table,
        test_frac=test_frac,
        validation_frac=validation_frac,
        eval_params=eval_params,
        seed=seed,
        n_test_users=n_test_users,
        n_validation_users=n_validation_users,
    )
    eval_data_split.initialize_users_split()

    # Load and apply profiles
    serialized_profiles = SerializedUserProfiles(user_profiles_path)
    assert serialized_profiles.load(), "Failed to load serialized profiles"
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
    users_with_profiles: dict[str, User] = {
        user.get_user_id(): user
        for user in users_source
        if user.text_profile is not None and len(user.text_profile.strip()) > 0
    }

    print(
        f"Found {len(users_with_profiles)} {eval_split} users with profiles out of "
        f"{len(users_source)} total {eval_split} users."
    )

    # Get possible book tags from users profiles
    book_tags: list[str] = list({
        tag
        for user in users_with_profiles.values()
        for tag in (user.tags or [])
    })

    if not users_with_profiles:
        raise ValueError("No test users found with profiles. Make sure the user profiles file is valid.")

    # Extract ALL books from the database to avoid a coverage leak: if only
    # eval-user books are tagged, the TabularClassifier can trivially
    # distinguish positive (always tagged) from negative (mostly untagged) items.
    logging.info("Extracting ALL books from the database...")
    all_books: dict[str, Book] = {
        item.get_item_id(): item
        for item in eval_data_split.db.items
    }
    print(f"Found {len(all_books)} total books in the database")

    if not all_books:
        raise ValueError("No books found for users with profiles")

    # Compute book tags
    # book_tags_results is a mapping of (book_id) -> [list of book tags]
    book_tags_results: dict[str, list[str]] = match_books_to_tags(
        books=all_books,
        book_tags=book_tags,
        model_name_or_path=model_name_or_path,
        top_k_tags=top_k_tags,
        batch_size=batch_size,
        cache_dir=cache_dir,
    )

    # Prepare results dictionary
    results = {
        "metadata": {
            "embedding_model": model_name_or_path,
            "num_books": len(all_books),
            "num_users_with_profiles": len(users_with_profiles),
            "book_tags_available": book_tags,
            "top_k_tags": top_k_tags,
            "seed": seed,
            "eval_params": eval_params,
            "user_profiles_path": str(user_profiles_path),
            "eval_split": eval_split,
        },
        "book_tags": book_tags_results,
    }

    # Save results data to JSON file
    results_file_path = results_dir / f"{results_file_prefix}_book_tags.json"
    with open(results_file_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to: {results_file_path}")

    # Save book tags to JSON file - use `user_profiles_path` as directory anchor!
    data_file_dir = user_profiles_path.parent / user_profiles_path.stem
    data_file_dir.mkdir(parents=True, exist_ok=True)

    sanitized_model_name = sanitize_name(model_name_or_path)
    data_file_path = data_file_dir / f"book_to_tags.{sanitized_model_name}.{eval_split}.json"
    with open(data_file_path, 'w') as f:
        json.dump(book_tags_results, f, indent=2)

    print(f"Saved book tags to: {data_file_path}")
    print(
        f"Successfully generated tags for {len(all_books)} books, from "
        f"{len(users_with_profiles)} {eval_split} users with profiles.")

    return results


def main():
    """Main entry point for command line execution."""
    # Parse command line arguments
    parser = setup_goodreads_arg_parser()

    # Set default model name (used for book and tag embeddings)
    parser.set_defaults(model_name="Qwen/Qwen3-Embedding-8B")

    parser.add_argument(
        "--top-k-tags",
        type=int,
        default=5,
        help="Number of top tags to assign to each book (default: 5)"
    )

    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )

    # Add user profiles path argument
    parser.add_argument(
        "--user-profiles-path",
        type=Path,
        required=True,
        help="Path to serialized user profiles JSON file"
    )

    # Add eval split argument
    parser.add_argument(
        "--eval-split",
        type=str,
        choices=["test", "validation"],
        default="test",
        help="Which split's users to use for book tags generation (default: test)",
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

    # Run book tags generation with command line arguments
    generate_goodreads_book_tags(
        model_name_or_path=model_name_or_path,
        db_path=args.db_path,
        interactions_table=args.interactions_table,
        users_table=args.users_table,
        books_table=args.books_table,
        authors_table=args.authors_table,
        test_frac=args.test_frac,
        validation_frac=args.validation_frac,
        eval_split=args.eval_split,
        results_dir=args.results_dir,
        user_profiles_path=args.user_profiles_path,
        batch_size=args.batch_size,
        seed=args.seed,
        eval_params=args.eval_param,
        top_k_tags=args.top_k_tags,
        cache_dir=cache_dir,
        log_level=args.log_level,
        n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users,
    )


if __name__ == "__main__":
    main()
