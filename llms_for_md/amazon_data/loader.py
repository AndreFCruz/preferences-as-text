"""Loader functions for Amazon Reviews 2023 dataset (DuckDB backend).

This module provides functions to load Amazon product metadata and reviews
from a DuckDB database into memory as Python objects.
"""

from __future__ import annotations

import logging

import duckdb
import pandas as pd
from tqdm.auto import tqdm

from .integrity import check_products
from .schema import AmazonProduct, AmazonReview, product_factory, review_factory

__all__ = [
    "load_products",
    "load_reviews",
]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_category_condition(
    category: str | None,
    table_alias: str = "p",
) -> tuple[list[str], list[str]]:
    """Build a WHERE clause fragment filtering on ``main_category``.

    Parameters
    ----------
    category : str, optional
        Amazon category name (exact match, case-insensitive, underscores
        treated as spaces).
    table_alias : str
        Alias of the product table in the query.

    Returns
    -------
    tuple[list[str], list[str]]
        SQL condition strings and corresponding parameter values.
    """
    conditions: list[str] = []
    params: list[str] = []
    if category:
        conditions.append(f"LOWER({table_alias}.main_category) = ?")
        params.append(category.lower().replace("_", " "))
    return conditions, params


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_products(
    con: duckdb.DuckDBPyConnection,
    category: str | None = None,
) -> dict[str, AmazonProduct]:
    """Load product metadata from DuckDB, optionally filtered by category.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Active (read-only) DuckDB connection.
    category : str, optional
        Filter by ``main_category`` (case-insensitive exact match).

    Returns
    -------
    dict[str, AmazonProduct]
        Mapping from ``parent_asin`` to ``AmazonProduct`` objects.
    """
    logger.info("Loading products from database...")

    conditions, params = _build_category_condition(category, table_alias="p")
    query = "SELECT p.* FROM product p"
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY p.parent_asin"

    df = con.execute(query, params).fetchdf()

    products: dict[str, AmazonProduct] = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading products"):
        product = product_factory(row.to_dict())
        products[product.parent_asin] = product

    # Never hand out char-split metadata.
    check_products(products.values(), source="the product table")

    logger.info("Loaded %s products", f"{len(products):,}")
    return products


def load_reviews(
    con: duckdb.DuckDBPyConnection,
    category: str | None = None,
    verified_purchase_only: bool = True,
) -> dict[str, AmazonReview]:
    """Load reviews from DuckDB with filtering and deduplication.

    When multiple reviews exist for the same ``(user_id, parent_asin)`` pair
    the most recent one (by ``timestamp``) is kept.

    No content-based filtering (e.g. minimum review text length) is applied
    here; that is deferred to the evaluation split logic.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Active (read-only) DuckDB connection.
    category : str, optional
        Filter by product ``main_category`` (case-insensitive exact match).
    verified_purchase_only : bool
        If True, only include verified-purchase reviews.  Default ``True``.

    Returns
    -------
    dict[str, AmazonReview]
        Mapping from ``review_id`` to ``AmazonReview`` objects.
    """
    logger.info("Loading reviews from database...")

    # Start building the query -- join to product table when filtering by category
    conditions: list[str] = []
    params: list[str | int] = []

    cat_conditions, cat_params = _build_category_condition(category, table_alias="p")
    needs_join = bool(cat_conditions)

    if needs_join:
        query = "SELECT r.* FROM review r JOIN product p ON r.parent_asin = p.parent_asin"
    else:
        query = "SELECT r.* FROM review r"

    conditions.extend(cat_conditions)
    params.extend(cat_params)

    # Verified purchase filter
    if verified_purchase_only:
        conditions.append("r.verified_purchase = true")

    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY r.user_id, r.parent_asin, r.timestamp"

    df = con.execute(query, params).fetchdf()

    # ------------------------------------------------------------------
    # Deduplicate: keep most recent review per (user_id, parent_asin)
    # ------------------------------------------------------------------
    if {"user_id", "parent_asin", "timestamp"}.issubset(df.columns):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        before = len(df)
        df = (
            df.sort_values(["user_id", "parent_asin", "timestamp"])
            .groupby(["user_id", "parent_asin"], as_index=False, sort=False)
            .tail(1)
        )
        removed = before - len(df)
        if removed > 0:
            logger.warning(
                "Deduped Amazon reviews: removed %s duplicate (user_id, parent_asin) rows; "
                "kept most recent by timestamp",
                removed,
            )

    # ------------------------------------------------------------------
    # Synthesize review_id and build objects
    # ------------------------------------------------------------------
    reviews: dict[str, AmazonReview] = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading reviews"):
        row_dict = row.to_dict()
        # Synthesize review_id after deduplication guarantees uniqueness
        row_dict["review_id"] = f"{row_dict['user_id']}_{row_dict['parent_asin']}"
        review = review_factory(row_dict)
        reviews[review.review_id] = review

    logger.info("Loaded %s reviews", f"{len(reviews):,}")
    return reviews
