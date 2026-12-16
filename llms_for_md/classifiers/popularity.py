import logging
from typing import Literal
from collections.abc import Collection

import numpy as np
from tqdm.auto import tqdm

from .base import BaseRecommender
from ._interactions_matrix import InteractionsMatrix
from ..generic_data.user import BaseUser, UserType
from ..generic_data.item import BaseItem
from ..eval_data import (
    UserInteractionsEvalPoint,
    UserItemInteractionEvalPoint,
)


class PopularityClassifier(BaseRecommender):
    """A classifier that recommends the most popular item.
    Popularity can be the number of reviews or the mean rating of reviews.
    """

    def __init__(
        self,
        popularity_type: Literal["count", "average"] = "average",
        oracle: bool = False,
        top_k: int = None,
    ):
        # Attributes
        self.popularity_type = popularity_type
        self.oracle = oracle
        self.top_k = top_k

        # Private attributes
        self._interactions_matrix: InteractionsMatrix = None
        self._logger = logging.getLogger(self.__class__.__name__)

    @classmethod
    def construct_from_baseline_name(cls, baseline_name: str, **model_kwargs) -> "PopularityClassifier":
        """Construct a PopularityClassifier from a baseline name."""
        # Popularity baselines
        baseline_name = baseline_name.lower()
        if baseline_name == "average_rating_baseline":
            return cls(popularity_type="average", oracle=False, **model_kwargs)

        elif baseline_name == "review_count_baseline":
            return cls(popularity_type="count", oracle=False, **model_kwargs)

        elif baseline_name == "oracle_average_rating_baseline":
            return cls(popularity_type="average", oracle=True, **model_kwargs)

        elif baseline_name == "oracle_review_count_baseline":
            return cls(popularity_type="count", oracle=True, **model_kwargs)

        else:
            logging.info(
                f"Baseline name does not correspond to a PopularityClassifier: "
                f"{baseline_name}")
            return None

    @property
    def details(self) -> dict:
        """Get the details of the model."""
        return {
            "class_name": self.__class__.__name__,
            "popularity_type": self.popularity_type,
            "oracle": self.oracle,
            "interactions_matrix_shape": (
                self._interactions_matrix.user_item_matrix.shape
                if self._interactions_matrix
                else None
            ),
        }

    def fit(self, train_users: list[BaseUser]):
        """Fit the classifier on the given training users."""
        # Guard: do not allow EVAL users to be used for training
        if any(u.user_type == UserType.EVAL for u in train_users):
            raise ValueError(
                "Popularity.fit received EVAL users; training must use PROFILE or FULL users only"
            )

        # Construct the interaction matrix
        self._interactions_matrix = InteractionsMatrix.construct_from_users(train_users)

    def predict_proba_item_interaction(
        self,
        samples: Collection[UserItemInteractionEvalPoint],
        **kwargs,
    ) -> np.ndarray:
        """Predict the probability of each item being interacted with."""
        raise NotImplementedError("predict_proba_item_interaction not implemented")

    def predict_proba_user_interactions(
        self,
        samples: Collection[UserInteractionsEvalPoint],
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[np.ndarray]:
        """Predict the probability of each item being interacted with for a given user.

        Parameters
        ----------
        samples : Collection[UserInteractionsEvalPoint]
            The evaluation points, each corresponding to a user and a set of candidate items.

        Returns
        -------
        users_probas : list[np.ndarray]
            The predicted probabilities of each item being interacted with for each user.
        """
        return [
            self.predict_proba_user_interactions_single_sample(sample)
            for sample in tqdm(samples, total=len(samples), desc="Predicting", disable=not show_pbar)
        ]

    def predict_proba_user_interactions_single_sample(self, sample: UserInteractionsEvalPoint) -> np.ndarray:
        """
        Predict the probability of each item being interacted with for a single user using a log scaling transformation.

        Parameters
        ----------
        sample : UserInteractionsEvalPoint
            A single evaluation point with a user and candidate items.

        Returns
        -------
        np.ndarray
            Scaled probability predictions for each candidate item, normalized to the range [0, 1].
        """
        # Get popularity of each item (unpersonalized to the user)
        items_popularity = np.array([
            self.get_item_popularity(item)
            for item in sample.items
        ], dtype=np.float32)

        # Apply log transformation to handle long-tailed distribution
        items_popularity_log = np.log1p(items_popularity)

        # Safely normalize predictions using min-max scaling on the log-transformed values
        min_val = items_popularity_log.min()
        max_val = items_popularity_log.max()
        if max_val == min_val:
            items_popularity_scaled = np.zeros_like(items_popularity_log)
        else:
            items_popularity_scaled = (items_popularity_log - min_val) / (max_val - min_val)

        if self.top_k is not None:
            # Get top-k items
            top_k_items = items_popularity_scaled.argsort()[-self.top_k:]
            items_popularity_scaled[~top_k_items] = 0.0
            items_popularity_scaled[top_k_items] = 1.0

        return items_popularity_scaled

    def get_item_popularity(self, item: BaseItem) -> float:
        """Get the popularity of a item."""
        # Use popularity count in DB (oracle)
        if self.oracle:
            return self._get_item_popularity_oracle(item)

        # Use observed popularity
        return self._get_item_popularity_observed(item.get_item_id())

    def _get_item_popularity_oracle(self, item: BaseItem) -> float:
        """Get the popularity of a item from the item's generic details.

        Notes
        -----
        Expects the item's `details` to optionally include keys like
        "popularity_count" or "popularity_average" depending on the
        configured `popularity_type`. Falls back to 0.0 if missing.
        """
        if self.popularity_type == "count":
            details = item.get_details() or {}
            return float(details.get("popularity_count", 0.0))
        elif self.popularity_type == "average":
            details = item.get_details() or {}
            return float(details.get("popularity_average", 0.0))
        else:
            raise ValueError(f"Invalid popularity type: {self.popularity_type}")

    def _get_item_popularity_observed(self, item_id: str) -> float:
        """Get the popularity of a item from the interactions matrix."""
        item_index = self._interactions_matrix.item_id_to_index.get(item_id)
        if item_index is None:
            self._logger.info(f"Item {item_id} not found in interactions matrix")
            return 0.0

        row_indices, _ = self._interactions_matrix.user_item_matrix[:, item_index].nonzero()
        if len(row_indices) == 0:
            return 0.0

        if self.popularity_type == "count":
            return row_indices.size
        elif self.popularity_type == "average":
            nonzero_values = self._interactions_matrix.user_item_matrix[row_indices, item_index]
            return nonzero_values.mean()
        else:
            raise ValueError(f"Invalid popularity type: {self.popularity_type}")
