"""AmazonUser class for aggregating Amazon reviews and product metadata.

Modeled after ``llms_for_md.goodreads_data.user.User`` (Amazon has no
separate user metadata table).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime

import numpy as np

from ..generic_data import BaseUser, UserType
from .schema import AmazonReview, AmazonProduct


class AmazonUser(BaseUser):
    """A mutable user class built entirely from Amazon review history.

    Parameters
    ----------
    interactions : list[AmazonReview]
        List of the user's reviews.
    products : list[AmazonProduct]
        List of products interacted with by the user.
    text_profile : str, optional
        Text profile of the user.
    interactions_used_for_text_profile : list[str], optional
        List of review_ids used to generate the text profile.
    tags : list[str], optional
        Tags of the user.
    user_type : UserType, optional
        Type of user instance (FULL, PROFILE, or EVAL). Defaults to FULL.
    """

    def __init__(
        self,
        interactions: list[AmazonReview],
        products: list[AmazonProduct],
        *,
        text_profile: str | None = None,
        interactions_used_for_text_profile: list[str] | None = None,
        tags: list[str] | None = None,
        user_type: UserType = UserType.FULL,
    ):
        # Validate inputs
        if len(interactions) == 0 or len(products) == 0:
            raise ValueError("Expected at least one interaction and one product, got 0.")

        # All interactions must belong to the same user
        user_ids = {it.get_user_id() for it in interactions}
        if len(user_ids) != 1:
            raise ValueError(f"Expected 1 user_id, got {len(user_ids)}: {user_ids}.")
        user_id = user_ids.pop()

        # Keep only products actually referenced in interactions
        product_ids_interacted_with = {it.parent_asin for it in interactions}
        products_interacted_with = [
            p for p in products if p.parent_asin in product_ids_interacted_with
        ]

        self._user_id = user_id
        self._interactions_map: dict[str, AmazonReview] = {
            it.review_id: it for it in interactions
        }
        self._products_map: dict[str, AmazonProduct] = {
            p.parent_asin: p for p in products_interacted_with
        }

        # Initialize base class (text_profile, tags, user_type)
        super().__init__(
            text_profile=text_profile,
            interactions_used_for_text_profile=interactions_used_for_text_profile,
            tags=tags,
            user_type=user_type,
        )

        # Helper lookup maps
        self._product_to_interaction_map: dict[str, str] = {}
        self._interaction_to_product_map: dict[str, str] = {}
        self._populate_helper_attributes()

        self._logger = logging.getLogger(__name__)

    # -----------------------------------------------------------------
    # Helper attribute population
    # -----------------------------------------------------------------
    def _populate_helper_attributes(self) -> None:
        self._product_to_interaction_map = {}
        self._interaction_to_product_map = {}
        for review in self.get_interactions_sorted():
            self._product_to_interaction_map[review.parent_asin] = review.review_id
            self._interaction_to_product_map[review.review_id] = review.parent_asin

    # -----------------------------------------------------------------
    # BaseUser abstract method implementations
    # -----------------------------------------------------------------
    @property
    def user_id(self) -> str:
        """Backwards compatibility alias.  Prefer ``get_user_id()``."""
        return self.get_user_id()

    def get_user_id(self) -> str:
        return self._user_id

    def get_interactions_sorted(self) -> list[AmazonReview]:
        """Reviews sorted chronologically (oldest first)."""
        return sorted(
            self._interactions_map.values(),
            key=lambda x: x.timestamp if x.timestamp is not None else datetime.min,
        )

    def get_items(self) -> list[AmazonProduct]:
        """Products interacted with by the user."""
        return list(self._products_map.values())

    @property
    def products(self) -> list[AmazonProduct]:
        """Alias for ``get_items()``."""
        return self.get_items()

    def split_interactions_on_date(
        self,
        cutoff_date: datetime,
    ) -> tuple[list[AmazonReview], list[AmazonReview]]:
        """Split interactions into before and on-or-after *cutoff_date*.

        Returns
        -------
        past_interactions, future_interactions : tuple
        """
        sorted_interactions = self.get_interactions_sorted()
        cutoff_idx = next(
            (
                i for i, it in enumerate(sorted_interactions)
                if it.timestamp and it.timestamp >= cutoff_date
            ),
            len(sorted_interactions),
        )

        past = sorted_interactions[:cutoff_idx]
        future = sorted_interactions[cutoff_idx:]

        assert all(i.timestamp and i.timestamp < cutoff_date for i in past)
        assert all(i.timestamp and i.timestamp >= cutoff_date for i in future)

        return past, future

    # -----------------------------------------------------------------
    # Text profile
    # -----------------------------------------------------------------
    def set_text_profile(
        self,
        text_profile: str,
        *,
        interactions_used_for_text_profile: list[str],
        tags: list[str] | None = None,
    ) -> None:
        """Set the text profile of the user."""
        self._logger.debug("Setting text profile for user_id=%s.", self.user_id)
        if self.text_profile is not None and len(self.text_profile.strip()) > 0:
            self._logger.warning(
                "Text profile for user_id=%s already set; overwriting.",
                self.user_id,
            )
        super().set_text_profile(
            text_profile,
            interactions_used_for_text_profile=interactions_used_for_text_profile,
            tags=tags,
        )

    # -----------------------------------------------------------------
    # Split into profile / eval
    # -----------------------------------------------------------------
    def split_into_user_profile_and_eval_data(
        self, min_review_length: int = 1
    ) -> tuple["AmazonUser", "AmazonUser"]:
        """Split user into profile (text reviews) and eval (remaining).

        Parameters
        ----------
        min_review_length : int
            Minimum review text length to be included in the profile subset.

        Returns
        -------
        user_profile, user_eval : tuple[AmazonUser, AmazonUser]
        """
        reviews_for_profile = [
            it for it in self.get_interactions_sorted()
            if ((text := it.get_review_text()) is not None and len(text) >= min_review_length)
        ]

        profile_ids = {it.review_id for it in reviews_for_profile}
        reviews_for_eval = [
            it for it in self.get_interactions_sorted()
            if it.review_id not in profile_ids
        ]

        user_profile = AmazonUser(
            interactions=reviews_for_profile,
            products=self.get_items(),
            text_profile=self.text_profile,
            interactions_used_for_text_profile=self.interactions_used_for_text_profile,
            tags=self.tags,
            user_type=UserType.PROFILE,
        )
        user_eval = AmazonUser(
            interactions=reviews_for_eval,
            products=self.get_items(),
            text_profile=self.text_profile,
            interactions_used_for_text_profile=self.interactions_used_for_text_profile,
            tags=self.tags,
            user_type=UserType.EVAL,
        )
        return user_profile, user_eval

    # -----------------------------------------------------------------
    # Lookup helpers
    # -----------------------------------------------------------------
    def interaction_to_product(self, review_id: str) -> AmazonProduct:
        """Get the ``AmazonProduct`` for a given *review_id*."""
        if review_id not in self._interactions_map:
            raise ValueError(
                f"Review review_id={review_id} not found in "
                f"user_id={self.get_user_id()} interactions."
            )
        parent_asin = self._interaction_to_product_map.get(review_id)
        if parent_asin is None or parent_asin not in self._products_map:
            raise ValueError(
                f"Product parent_asin={parent_asin} not found in "
                f"user_id={self.get_user_id()} products."
            )
        return self._products_map[parent_asin]

    def product_to_interaction(self, parent_asin: str) -> AmazonReview:
        """Get the ``AmazonReview`` for a given *parent_asin*."""
        review_id = self._product_to_interaction_map.get(parent_asin)
        if review_id is None:
            raise ValueError(
                f"No review found for parent_asin={parent_asin} "
                f"from user_id={self.user_id}."
            )
        return self._interactions_map[review_id]

    # -----------------------------------------------------------------
    # Statistics
    # -----------------------------------------------------------------
    def compute_average_rating_given_interactions(
        self, interactions: list[AmazonReview]
    ) -> float:
        """Average rating over a list of interactions."""
        ratings = [
            it.get_rating_value()
            for it in interactions
            if it.get_rating_value() is not None and it.get_rating_value() > 0
        ]
        return float(np.mean(ratings)) if ratings else 0.0

    def compute_category_stats_given_interactions(
        self, interactions: list[AmazonReview]
    ) -> list[dict]:
        """Category statistics for a set of interactions.

        Returns
        -------
        list[dict]
            Each dict has ``category``, ``n_interactions``, ``avg_rating``.
            Sorted descending by ``n_interactions``.
        """
        category_stats: dict[str, list[dict]] = defaultdict(list)

        for review in interactions:
            product = self.interaction_to_product(review.review_id)
            cats = product.categories if product.categories else []
            if not cats and product.main_category:
                cats = [product.main_category]
            for cat in cats:
                if review.rating is not None:
                    category_stats[cat].append({"rating": review.rating})

        agg = [
            {
                "category": cat,
                "n_interactions": len(stats),
                "avg_rating": float(np.mean([s["rating"] for s in stats])),
            }
            for cat, stats in category_stats.items()
        ]
        return sorted(agg, key=lambda x: x["n_interactions"], reverse=True)

    # -----------------------------------------------------------------
    # describe()
    # -----------------------------------------------------------------
    def get_interaction_ids_before_cutoff_date(
        self, cutoff_date: datetime
    ) -> list[str]:
        """Review IDs with timestamp strictly before *cutoff_date*."""
        return [
            r.review_id
            for r in self.get_interactions_sorted()
            if r.timestamp and r.timestamp < cutoff_date
        ]

    def describe(  # noqa: C901
        self,
        *,
        interaction_ids_to_include: list[str] | None = None,
        cutoff_date: datetime | None = None,
        include_user_stats: bool = True,
        max_reviews: int | None = None,
        top_n: int = 3,
    ) -> str:
        """Generate a textual description of the user's product preferences.

        Parameters
        ----------
        interaction_ids_to_include : list[str], optional
            Explicit set of interaction IDs.
        cutoff_date : datetime, optional
            Only interactions before this date are included.
        include_user_stats : bool
            Whether to include aggregate statistics (default True).
        max_reviews : int, optional
            Cap on the number of reviews to include.
        top_n : int
            Number of top categories to show (default 3).

        Returns
        -------
        str
            User preference description for LLM prompts.
        """
        # Resolve interactions to include
        if cutoff_date is not None:
            assert interaction_ids_to_include is None, \
                "Cannot specify both interaction_ids_to_include and cutoff_date."
            interaction_ids_to_include = self.get_interaction_ids_before_cutoff_date(cutoff_date)

        if interaction_ids_to_include is not None:
            interactions_to_consider = [
                self._interactions_map[rid]
                for rid in interaction_ids_to_include
                if rid in self._interactions_map
            ]
        else:
            interactions_to_consider = self.get_interactions_sorted()

        if len(interactions_to_consider) < len(self.get_interactions_sorted()):
            self._logger.info(
                "Using subset of interactions for user description "
                "(user_id=%s, n=%d/%d).",
                self.get_user_id(),
                len(interactions_to_consider),
                len(self.get_interactions_sorted()),
            )

        # Sort oldest-to-newest
        interactions_to_consider = sorted(
            interactions_to_consider,
            key=lambda x: x.timestamp if x.timestamp is not None else datetime.min,
        )

        if not interactions_to_consider:
            self._logger.error(
                "describe() called with empty interactions "
                "(cutoff_date=%s, user_id=%s).",
                cutoff_date, self.user_id,
            )
            return "**New user with no interactions.**"

        # Header: count + average rating
        avg_rating = self.compute_average_rating_given_interactions(interactions_to_consider)
        user_info = (
            f"User has reviewed {len(interactions_to_consider)} "
            f"{'products' if len(interactions_to_consider) > 1 else 'product'} "
            f"and gave an average rating of {avg_rating:.1f} (out of 5).\n"
        )

        # Category stats
        if include_user_stats:
            sorted_stats = self.compute_category_stats_given_interactions(interactions_to_consider)
            cat_lines = "\n".join(
                f"- {s['category']}: User reviewed {s['n_interactions']} product(s), "
                f"and gave an average star rating of {s['avg_rating']:.1f}."
                for s in sorted_stats[:top_n]
            )
            top_cats = [s["category"] for s in sorted_stats[:top_n]]
            verb = "categories are" if len(top_cats) > 1 else "category is"
            user_info += (
                f"\nTheir most reviewed {verb} {', '.join(top_cats)}:\n"
                f"{cat_lines}\n"
            )

        # Cap number of reviews shown
        if max_reviews is not None:
            interactions_to_consider = interactions_to_consider[-max_reviews:]

        # Past interactions listing
        interaction_lines = []
        for review in interactions_to_consider:
            product = self.interaction_to_product(review.review_id)
            product_desc = product.describe(concise=True, max_reviews=0)
            review_desc = review.describe()
            interaction_lines.append(f"- {product_desc} | User's {review_desc}.")

        past_str = (
            "User's past products reviewed (from oldest to most recent):\n"
            + "\n".join(interaction_lines)
        )
        return user_info + "\n" + past_str
