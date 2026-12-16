"""Amazon DB that conforms to the generic BaseDB interface (DuckDB backend).

This class wraps the loader functions in ``llms_for_md.amazon_data.loader``
to materialize a consistent, in-memory object graph using the generic
``BaseDB`` interface with:

- Items: ``AmazonProduct``
- Interactions: ``AmazonReview``
- Users: ``AmazonUser``
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb

from ..generic_data.db import BaseDB
from .schema import AmazonProduct, AmazonReview
from .user import AmazonUser
from . import loader as amazon_loader


DEFAULT_DB_PATH = Path("~/data/amazon/amazon.db").expanduser()


class AmazonDB(BaseDB[AmazonUser, AmazonProduct, AmazonReview]):
    """DuckDB-backed dataset for Amazon Reviews 2023.

    Parameters
    ----------
    db_path : str | Path
        Path to the DuckDB database file.
    category : str, optional
        Amazon category to filter on (case-insensitive exact match on
        ``main_category``).  If ``None``, all categories are loaded.
    verified_purchase_only : bool
        Only include verified-purchase reviews.  Default ``True``.
    """

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        *,
        category: str | None = None,
        verified_purchase_only: bool = True,
    ) -> None:
        super().__init__()
        self._db_path = Path(db_path).expanduser()
        self._category = category
        self._verified_purchase_only = verified_purchase_only
        self._logger = logging.getLogger(self.__class__.__name__)

    # -----------------------------------------------------------------
    # BaseDB hook implementations
    # -----------------------------------------------------------------
    def load_interactions(self, **loader_kwargs) -> dict[str, AmazonReview]:
        """Load Amazon reviews from DuckDB (with filtering & dedup).

        Returns
        -------
        dict[str, AmazonReview]
            Mapping from ``review_id`` to ``AmazonReview``.
        """
        with self._connect() as con:
            return amazon_loader.load_reviews(
                con,
                category=self._category,
                verified_purchase_only=self._verified_purchase_only,
            )

    def load_items(self, **loader_kwargs) -> dict[str, AmazonProduct]:
        """Load Amazon product metadata from DuckDB.

        Returns
        -------
        dict[str, AmazonProduct]
            Mapping from ``parent_asin`` to ``AmazonProduct``.
        """
        with self._connect() as con:
            return amazon_loader.load_products(
                con,
                category=self._category,
            )

    def load_users(
        self,
        *,
        interactions: dict[str, AmazonReview],
        items: dict[str, AmazonProduct],
        **loader_kwargs,
    ) -> dict[str, AmazonUser]:
        """Construct ``AmazonUser`` objects from interactions and items.

        Users are built entirely from review history (no separate user
        metadata table in the Amazon dataset).

        Returns
        -------
        dict[str, AmazonUser]
            Mapping from ``user_id`` to ``AmazonUser``.
        """
        # Group interactions by user_id
        user_id_to_reviews: dict[str, list[AmazonReview]] = defaultdict(list)
        for review in interactions.values():
            user_id_to_reviews[review.user_id].append(review)

        # Build user objects
        users: dict[str, AmazonUser] = {}
        for user_id, user_reviews in user_id_to_reviews.items():
            # Collect products this user reviewed
            product_ids = {r.parent_asin for r in user_reviews}
            user_products = [items[pid] for pid in product_ids if pid in items]

            if not user_products:
                self._logger.info(
                    "Skipping user_id=%s -- none of their reviewed products "
                    "are in the loaded product set",
                    user_id,
                )
                continue

            users[user_id] = AmazonUser(
                interactions=user_reviews,
                products=user_products,
            )

        self._logger.info("Created %s AmazonUser objects", f"{len(users):,}")
        return users

    def populate_relationships(
        self,
        *,
        users: dict[str, AmazonUser],
        items: dict[str, AmazonProduct],
        interactions: dict[str, AmazonReview],
        **loader_kwargs,
    ) -> None:
        """Link reviews to products (``AmazonProduct.reviews``).

        Only reviews with non-trivial text (> 10 chars) are attached to
        product objects.
        """
        self._logger.info("Populating relationships between products and reviews...")

        # Index reviews by parent_asin
        product_to_reviews: dict[str, list[AmazonReview]] = defaultdict(list)
        for review in interactions.values():
            if review.text and len(review.text.strip()) > 10:
                product_to_reviews[review.parent_asin].append(review)

        total_linked = 0
        for parent_asin, product in items.items():
            product.reviews = product_to_reviews.get(parent_asin, [])
            total_linked += len(product.reviews)

        self._logger.info(
            "Linked %s reviews to %s products; "
            "%s interactions had no/trivial review text or no matching product.",
            f"{total_linked:,}",
            f"{len(items):,}",
            f"{len(interactions) - total_linked:,}",
        )

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------
    def _connect(self) -> duckdb.DuckDBPyConnection:
        """Open a read-only DuckDB connection."""
        return duckdb.connect(str(self._db_path), read_only=True)

    @property
    def extras(self) -> dict[str, Any]:
        """Amazon-specific metadata beyond what BaseDB provides."""
        return {
            "db_path": str(self._db_path),
            "category": self._category,
            "verified_purchase_only": self._verified_purchase_only,
        }
