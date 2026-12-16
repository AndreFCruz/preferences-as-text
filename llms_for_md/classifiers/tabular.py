import json
import logging
from pathlib import Path
from typing import Literal
from collections.abc import Collection

import numpy as np
from tqdm.auto import tqdm
from scipy.spatial.distance import cosine, euclidean

from .base import BaseRecommender
from ..generic_data.user import BaseUser, UserType
from ..eval_data import (
    UserInteractionsEvalPoint,
    UserItemInteractionEvalPoint,
)


class TabularClassifier(BaseRecommender):
    """A tabular-features-based recommender using item and user tags.

    This classifier uses tabular features (tags) for both items and users
    to compute recommendations based on distance metrics in the feature space.

    Parameters
    ----------
    item_to_tags : dict[str, list[str]]
        Mapping from item IDs to their associated tags.
    user_to_tags : dict[str, list[str]]
        Mapping from user IDs to their associated tags.
    distance_metric : {"cosine", "euclidean", "dot_product"}
        Distance metric to use for computing similarities. Default is "dot_product".
    top_k : int, optional
        If provided, only return the top-k most similar items as positive predictions.
    seed : int, optional
        Random seed for reproducibility. Default is 42.

    Notes
    -----
    - Tags form a common vocabulary space between users and items
    - Features are binary (1 if tag is present, 0 otherwise)
    - Recommendations are computed by similarity in this tabular feature space
    - Missing items/users are handled gracefully with zero vectors
    """

    @classmethod
    def construct_from_files(
        cls,
        *,
        item_to_tags_path: Path | None = None,
        book_to_tags_path: Path | None = None,
        user_to_tags_path: Path,
        tag_to_cluster_path: Path | None = None,
        feature_encoding: Literal["binary", "count"] = "binary",
        use_idf_weighting: bool = False,
        distance_metric: Literal["cosine", "euclidean", "dot_product"] = "dot_product",
        top_k: int = None,
        seed: int = 42,
    ) -> "TabularClassifier":
        """Construct a TabularClassifier from files."""
        if not ((item_to_tags_path is not None) ^ (book_to_tags_path is not None)):
            raise ValueError(
                f"Exactly one of item_to_tags_path or book_to_tags_path must be provided; "
                f"got {item_to_tags_path} and {book_to_tags_path}"
            )

        if item_to_tags_path is None:
            item_to_tags_path = book_to_tags_path

        # Load item-to-tags and user-to-tags
        print(f"Loading item-to-tags from {item_to_tags_path}")
        with open(item_to_tags_path, "r") as f:
            item_to_tags = json.load(f)

        # Load user-to-tags
        print(f"Loading user-to-tags from {user_to_tags_path}")
        with open(user_to_tags_path, "r") as f:
            user_to_tags = json.load(f)

        # Load tag-to-cluster
        tag_to_cluster = None
        if tag_to_cluster_path is not None:
            print(f"Loading tag-to-cluster from {tag_to_cluster_path}")
            with open(tag_to_cluster_path, "r") as f:
                tag_to_cluster = json.load(f)

        return cls(
            item_to_tags=item_to_tags,
            user_to_tags=user_to_tags,
            tag_to_cluster=tag_to_cluster,
            feature_encoding=feature_encoding,
            use_idf_weighting=use_idf_weighting,
            distance_metric=distance_metric,
            top_k=top_k,
            seed=seed,
        )

    def __init__(
        self,
        *,
        # item_to_tags is the generic name; book_to_tags is accepted as an alias
        item_to_tags: dict[str, list[str]] | None = None,
        book_to_tags: dict[str, list[str]] | None = None,
        user_to_tags: dict[str, list[str]],
        tag_to_cluster: dict[str, int] | None = None,
        feature_encoding: Literal["binary", "count"] = "binary",
        use_idf_weighting: bool = False,
        distance_metric: Literal["cosine", "euclidean", "dot_product"] = "dot_product",
        top_k: int = None,
        seed: int = 42,
    ):
        # Store input parameters
        if item_to_tags is None and book_to_tags is not None:
            # Backwards-compat: allow callers still using book_to_tags
            item_to_tags = book_to_tags
        self.item_to_tags: dict[str, list[str]] = item_to_tags or {}
        self.user_to_tags: dict[str, list[str]] = user_to_tags
        self.tag_to_cluster: dict[str, int] | None = tag_to_cluster
        self._feature_encoding = feature_encoding
        self._use_idf_weighting = use_idf_weighting

        self.distance_metric = distance_metric
        self.top_k = top_k
        self.seed = seed

        # Initialize random number generator
        self.rng = np.random.RandomState(seed)

        self._logger = logging.getLogger(self.__class__.__name__)

        # Build common vocabulary from all tags and tag->index mapping
        self.feature_vocabulary, self.tag_to_feature_index = self._build_feature_space(
            item_to_tags=self.item_to_tags,
            user_to_tags=user_to_tags,
            tag_to_cluster=tag_to_cluster,
        )

        # Compute IDF weights before building feature vectors
        self._idf_weights = self._compute_idf_weights() if use_idf_weighting else None

        # Precompute feature matrices
        self._item_features = self._build_item_features()
        self._user_features = self._build_user_features()

        # Setup distance function
        self._distance_function = self._get_distance_function()

    @property
    def details(self) -> dict:
        """Get the details of the model."""
        return {
            "class_name": self.__class__.__name__,
            "distance_metric": self.distance_metric,
            "top_k": self.top_k,
            "seed": self.seed,
            "feature_encoding": self._feature_encoding,
            "use_idf_weighting": self._use_idf_weighting,
            "vocabulary_size": len(self.feature_vocabulary),
            "n_items": len(self.item_to_tags),
            "n_users": len(self.user_to_tags),
            "item_features_shape": (
                (len(self._item_features), len(self.feature_vocabulary))
                if self._item_features is not None else None
            ),
            "user_features_shape": (
                (len(self._user_features), len(self.feature_vocabulary))
                if self._user_features is not None else None
            ),
        }

    def _build_feature_space(
        self,
        *,
        item_to_tags: dict[str, list[str]],
        user_to_tags: dict[str, list[str]],
        tag_to_cluster: dict[str, int] | None = None,
    ) -> tuple[list[str], dict[str, int]]:
        """Build feature space: (tag)->(feature index) and (feature index)->(feature name).

        This method constructs a feature vocabulary and mapping from tag strings
        to feature indices. The mapping strategy depends on whether tag clustering
        is available:

        * If a tag appears in `tag_to_cluster`, it is mapped to the feature
          dimension representing its cluster (shared with every other tag in
          the same cluster).
        * If a tag is *not* part of the mapping, it receives its own
          dedicated feature dimension so that previously unseen /
          unclustered tags are still represented.

        The resulting feature-space therefore has::

            n_features = n_unique_clusters + n_unmapped_tags

        and `tag_to_index` maps every raw tag string to the
        corresponding feature index (either a cluster index or a unique tag
        index).

        Parameters
        ----------
        item_to_tags : dict[str, list[str]]
            Mapping from item IDs to their associated tags.
        user_to_tags : dict[str, list[str]]
            Mapping from user IDs to their associated tags.
        tag_to_cluster : dict[str, int] | None, optional
            Mapping from tag strings to cluster IDs. If None, every tag is
            treated as its own feature.

        Returns
        -------
        feature_index_to_name : list[str]
            List of feature names (cluster names + unmapped tags), where the
            feature index is the index of the feature in the list.
        tag_to_feature_index : dict[str, int]
            Mapping from tag strings to feature indices
        """

        # Collect universe of tags present in the provided mappings
        all_tags: set[str] = set()
        for tags in item_to_tags.values():
            all_tags.update(tags)
        for tags in user_to_tags.values():
            all_tags.update(tags)

        if tag_to_cluster is not None and len(tag_to_cluster) > 0:
            # 1. Build mapping from cluster-id (int) -> contiguous feature index
            #    (in case feature indices are not contiguous)
            cluster_ids = sorted({tag_to_cluster[tag] for tag in tag_to_cluster})
            cluster_id_to_feature_index: dict[int, int] = {
                cid: idx for idx, cid in enumerate(cluster_ids)
            }

            # 2. Assign feature indices for unmapped tags (those that do not
            #    appear in `tag_to_cluster`)
            unmapped_tags = sorted(tag for tag in all_tags if tag not in tag_to_cluster)
            if len(unmapped_tags) > 0:
                self._logger.warning(f"Found {len(unmapped_tags)} tags unmapped to clusters")

            start_idx = max(cluster_id_to_feature_index.values()) + 1
            unmapped_tag_to_feature_index: dict[str, int] = {
                tag: start_idx + i for i, tag in enumerate(unmapped_tags)
            }

            # 3. Build `tag_to_index` - every tag (mapped or unmapped)
            #    receives a feature index according to the above rules.
            tag_to_feature_index: dict[str, int] = {}
            for tag in all_tags:
                if tag in tag_to_cluster:
                    tag_to_feature_index[tag] = cluster_id_to_feature_index[tag_to_cluster[tag]]
                else:
                    tag_to_feature_index[tag] = unmapped_tag_to_feature_index[tag]

        else:
            # Otherwise, treat every tag as its own feature.
            tag_to_feature_index = {tag: idx for idx, tag in enumerate(all_tags)}

        # Build human-readable vocabulary list: (feature index) -> (feature name)
        feature_index_to_name: list[str] = [None] * (max(tag_to_feature_index.values()) + 1)
        for tag, feat_idx in tag_to_feature_index.items():
            feature_index_to_name[feat_idx] = tag

        return feature_index_to_name, tag_to_feature_index

    def _compute_idf_weights(self) -> np.ndarray:
        """Compute smoothed IDF weights from item tag frequencies.

        IDF = log((n_items + 1) / (doc_freq + 1)) + 1, where doc_freq
        counts how many items have at least one tag mapping to each feature.
        """
        n_items = len(self.item_to_tags)
        doc_freq = np.zeros(len(self.feature_vocabulary), dtype=np.float32)
        for tags in self.item_to_tags.values():
            seen_indices: set[int] = set()
            for tag in tags:
                if tag in self.tag_to_feature_index:
                    idx = self.tag_to_feature_index[tag]
                    if idx not in seen_indices:
                        doc_freq[idx] += 1
                        seen_indices.add(idx)
        return np.log((n_items + 1) / (doc_freq + 1)) + 1

    def _build_feature_vector(self, tags: list[str]) -> np.ndarray:
        """Build a feature vector from a list of tags.

        Uses binary or count encoding depending on ``self._feature_encoding``,
        and optionally applies IDF weighting.
        """
        feature_vector = np.zeros(len(self.feature_vocabulary), dtype=np.float32)
        use_count = self._feature_encoding == "count"
        for tag in tags:
            if tag in self.tag_to_feature_index:
                idx = self.tag_to_feature_index[tag]
                if use_count:
                    feature_vector[idx] += 1.0
                else:
                    feature_vector[idx] = 1.0
            else:
                self._logger.warning(f"Tag {tag} not found in feature vocabulary; skipping")
        if self._idf_weights is not None:
            feature_vector *= self._idf_weights
        return feature_vector

    def _build_item_features(self) -> dict[str, np.ndarray]:
        """Build feature vectors for all items."""
        assert self.tag_to_feature_index is not None and self.feature_vocabulary is not None
        return {
            item_id: self._build_feature_vector(tags)
            for item_id, tags in self.item_to_tags.items()
        }

    def _build_user_features(self) -> dict[str, np.ndarray]:
        """Build feature vectors for all users."""
        assert self.tag_to_feature_index is not None and self.feature_vocabulary is not None
        return {
            user_id: self._build_feature_vector(tags)
            for user_id, tags in self.user_to_tags.items()
        }

    def _get_distance_function(self):
        """Get the distance function based on the specified metric."""
        if self.distance_metric == "cosine":
            return cosine
        elif self.distance_metric == "euclidean":
            return euclidean
        elif self.distance_metric == "dot_product":
            return lambda x, y: len(x) - np.dot(x, y)
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")

    def _compute_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute similarity between two feature vectors.

        Returns a similarity score (higher = more similar).
        """
        # Handle edge cases
        if np.allclose(vec1, 0) and np.allclose(vec2, 0):
            return 0.0  # Both vectors are zero
        if np.allclose(vec1, 0) or np.allclose(vec2, 0):
            return 0.0  # One vector is zero

        # Compute distance and convert to similarity
        distance = self._distance_function(vec1, vec2)

        # Convert distance to similarity
        if self.distance_metric == "cosine":
            # Cosine distance is 1 - cosine similarity, so similarity = 1 - distance
            similarity = 1.0 - distance
        else:
            # For euclidean/manhattan, use inverse relationship
            # Add small epsilon to avoid division by zero
            similarity = 1.0 / (1e-2 + distance)

        return similarity

    def get_user_features(self, user_id: str) -> np.ndarray:
        """Get feature vector for a user. Returns zero vector if user not found."""
        if user_id in self._user_features:
            return self._user_features[user_id].copy()
        else:
            self._logger.debug(f"User {user_id} not found in user features; returning zero vector")
            return np.zeros(len(self.feature_vocabulary), dtype=np.float32)

    def get_item_features(self, item_id: str) -> np.ndarray:
        """Get feature vector for an item. Returns zero vector if item not found."""
        if item_id in self._item_features:
            return self._item_features[item_id].copy()
        else:
            self._logger.debug(f"Item {item_id} not found in item features; returning zero vector")
            return np.zeros(len(self.feature_vocabulary), dtype=np.float32)

    def fit(self, train_users: list[BaseUser]):
        """Fit the model on the given training users.

        For this tabular recommender, fitting is essentially a no-op since
        the features are precomputed from the provided tag mappings.
        """
        if any(u.user_type == UserType.EVAL for u in train_users):
            raise ValueError("Tabular.fit received EVAL users; training must use PROFILE or FULL users only")

        self._logger.info(
            f"TabularRecommender received {len(train_users)} users to fit on. "
            f"Features are precomputed from provided tag mappings, so no training needed."
        )

    def predict_proba_item_interaction(
        self,
        samples: Collection[UserItemInteractionEvalPoint],
        **kwargs,
    ) -> np.ndarray:
        """Predict the probability of each item being interacted with."""
        predictions = []
        for sample in samples:
            user_features = self.get_user_features(sample.user_profile.get_user_id())
            item_features = self.get_item_features(sample.item.get_item_id())
            similarity = self._compute_similarity(user_features, item_features)
            predictions.append(similarity)
        return np.array(predictions, dtype=np.float32)

    def predict_proba_user_interactions(
        self,
        samples: Collection[UserInteractionsEvalPoint],
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[np.ndarray]:
        """Predict the probability of each item being interacted with for each given user."""
        return [
            self.predict_proba_user_interactions_single_sample(sample)
            for sample in tqdm(samples, total=len(samples), desc="Predicting", disable=not show_pbar)
        ]

    def predict_proba_user_interactions_single_sample(
        self,
        sample: UserInteractionsEvalPoint,
    ) -> np.ndarray:
        """Predict the probability of each item being interacted with for a single user."""
        user_features = self.get_user_features(sample.user_profile.get_user_id())

        # Compute similarities to all candidate items
        similarities = np.array([
            self._compute_similarity(user_features, self.get_item_features(item.get_item_id()))
            for item in sample.items
        ], dtype=np.float32)

        # Apply top-k filtering if specified
        if self.top_k is not None and len(similarities) > self.top_k:
            # Get indices of top-k most similar items
            top_k_indices = similarities.argsort()[-self.top_k:]
            # Set non-top-k similarities to 0
            filtered_similarities = np.zeros_like(similarities)
            filtered_similarities[top_k_indices] = similarities[top_k_indices]
            similarities = filtered_similarities

        # Normalize to [0, 1] range if needed
        if similarities.max() > 0:
            similarities = similarities / similarities.max()

        return similarities
