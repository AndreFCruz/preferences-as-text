import logging
from collections.abc import Collection
from typing import Any

import numpy as np
from tqdm.auto import tqdm
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares

from ..generic_data.user import BaseUser, UserType
from ..eval_data import (
    UserInteractionsEvalPoint,
    UserItemInteractionEvalPoint,
)
from .base import BaseRecommender
from ._interactions_matrix import InteractionsMatrix


class CollaborativeFilteringClassifier(BaseRecommender):
    """A classifier that recommends the most similar item.

    Notes
    -----
    - Uses the `implicit` library to fit an ALS model.
    - Default hyperparameters: ``factors=100``, ``regularization=0.01``.
    """

    def __init__(
        self,
        factors: int = 100,
        regularization: float = 0.01,
        iterations: int = 15,
        seed: int = 42,
        **model_kwargs,
    ):
        # Model kwargs
        self._model_kwargs = dict(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            **model_kwargs,
        )
        self._model_kwargs.setdefault("random_state", seed)
        self._model_kwargs.setdefault("calculate_training_loss", True)

        # Attributes
        self._seed = seed
        self._rng = np.random.RandomState(seed)

        self._model: AlternatingLeastSquares | None = None
        self._interactions_matrix: InteractionsMatrix | None = None

        self._logger = logging.getLogger(self.__class__.__name__)

    @property
    def details(self) -> dict:
        """Get the details of the model."""
        return {
            "class_name": self.__class__.__name__,
            "model_name": self._model.__class__.__name__ if self._model else None,
            "model_kwargs": self._model_kwargs,
            "seed": self._seed,
            "interactions_matrix_shape": (
                self._interactions_matrix.user_item_matrix.shape
                if self._interactions_matrix
                else None
            ),
        }

    def reset(self):
        """Reset the model to its initial state."""
        self._model = None
        self._interactions_matrix = None
        self._logger.info("Model reset")

    def _require_trained_state(self) -> tuple[AlternatingLeastSquares, InteractionsMatrix]:
        """Return the trained ALS model and interactions matrix."""
        if self._model is None or self._interactions_matrix is None:
            raise RuntimeError("CollaborativeFilteringClassifier must be fit before calling this method")
        return self._model, self._interactions_matrix

    def fit(self, train_users: Collection[BaseUser], **model_kwargs: Any) -> None:
        """Fit the model on the interactions of the given users.

        Parameters
        ----------
        train_users : list[BaseUser]
            List of User objects containing their interaction histories

        Notes
        -----
        Converts user interactions into a sparse matrix format and fits an
        Alternating Least Squares (ALS) model from the implicit library.
        """
        if self._interactions_matrix is not None or self._model is not None:
            self._logger.warning("Model was already fit; deleting previous parameters and re-fitting...")
            self.reset()

        # Guard: do not allow EVAL users to be used for training
        if any(u.user_type == UserType.EVAL for u in train_users):
            raise ValueError("CF.fit received EVAL users; training must use PROFILE or FULL users only")

        # Construct the interaction matrix
        train_users_list = list(train_users)
        self._interactions_matrix = InteractionsMatrix.construct_from_users(train_users_list)

        # Update model kwargs
        self._model_kwargs.update(model_kwargs)

        # Initialize and fit ALS model from implicit
        self._model = AlternatingLeastSquares(**self._model_kwargs)
        self._model.fit(self._interactions_matrix.user_item_matrix)

    def partial_fit(self, train_users: Collection[BaseUser]) -> None:
        """Fit the model on the interactions of the given users.

        The user and item latent factors will NOT be jointly updated; instead,
        only the new user's latent factors will be computed.

        Therefore, interactions on unseen items are ignored.

        Parameters
        ----------
        train_users : list[BaseUser]
            List of User objects containing their interaction histories
        """
        # Guard: do not allow EVAL users during partial fit
        for user in train_users:
            if user.user_type == UserType.EVAL:
                raise ValueError("CF.partial_fit received an EVAL user; expected PROFILE/FULL")
            self.fold_in_new_user_interactions(user)

    def fold_in_new_user_interactions(self, user: BaseUser) -> np.ndarray:
        """Fit the user-specific latent factors for the given user.

        Interactions on unseen items are ignored.

        If the user was already seen, their latent factors are updated.
        Otherwise, a new row is added to the matrix of user latent factors U,
        and optimized using the ALS algorithm.

        Parameters
        ----------
        user : BaseUser
            User object containing their interaction history

        Returns
        -------
        user_factors : np.ndarray
            The optimized latent factors of the new user.
        """
        # Guard: at inference fold-in, we expect a PROFILE user profile (from the eval set)
        if user.user_type != UserType.PROFILE:
            raise ValueError(f"fold_in_new_user_interactions expects PROFILE user; got {user.user_type}")

        model, interactions_matrix = self._require_trained_state()

        # Construct dense row of user-item interactions
        user_interactions_row = interactions_matrix.construct_user_interactions_row(user)

        # Update the user-item matrix with the new interactions
        interactions_matrix.update_user_interactions(
            user_id=user.get_user_id(),
            interactions_row=user_interactions_row,
            add_if_missing=True,
        )

        # Get the user's row index (already added by update_user_interactions above)
        user_idx = interactions_matrix.get_user_index(
            user.get_user_id(),
            add_if_missing=False,
            raise_missing_user_error=True,
        )

        # Skip if no interactions with known items
        has_known_interactions = np.any(
            user_interactions_row != InteractionsMatrix.MISSING_INTERACTION
        )
        if not has_known_interactions:
            # Ensure user_factors is large enough (zeros = unpersonalized predictions)
            if user_idx >= model.user_factors.shape[0]:
                n_new = user_idx + 1 - model.user_factors.shape[0]
                model.user_factors = np.concatenate([
                    model.user_factors,
                    np.zeros((n_new, model.user_factors.shape[1]), dtype=model.dtype),
                ])
            self._logger.info(f"User {user.get_user_id()} has no interactions with known items, skipping fold-in")
            return model.user_factors[user_idx]

        # Delegate to implicit's partial_fit_users: computes user factors using
        # the full ALS formula via C++, auto-resizes user_factors for new users,
        # applies alpha scaling, and invalidates internal caches.
        user_items_csr = csr_matrix(user_interactions_row.reshape(1, -1))
        model.partial_fit_users(
            userids=np.array([user_idx]),
            user_items=user_items_csr,
        )

        self._logger.debug(f"Folded in user {user.get_user_id()}")
        return model.user_factors[user_idx]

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
        update_user_factors: bool = True,
        **kwargs: Any,
    ) -> list[np.ndarray]:
        """Predict the probability of each item being interacted with for each given user."""
        return [
            self.predict_proba_user_interactions_single_sample(sample, update_user_factors=update_user_factors)
            for sample in tqdm(samples, total=len(samples), desc="Predicting", disable=not show_pbar)
        ]

    def predict_proba_user_interactions_single_sample(
        self,
        sample: UserInteractionsEvalPoint,
        *,
        update_user_factors: bool = True,
    ) -> np.ndarray:
        """Predict the probability of a given set of interactions for a given user."""
        # Partial fit the model on the user's interactions
        if update_user_factors:
            self.fold_in_new_user_interactions(sample.user_profile)

        model, interactions_matrix = self._require_trained_state()

        # Get the user's row index
        user_idx = interactions_matrix.get_user_index(
            sample.user_profile.get_user_id(),
            add_if_missing=False,
            raise_missing_user_error=False,
        )
        if user_idx is None:
            # Sanity check - this can only be reached if we don't update user factors
            assert not update_user_factors
            self._logger.info(
                f"User {sample.user_profile.get_user_id()} not found in interactions matrix; "
                "returning null predictions"
            )
            return np.zeros(len(sample.items), dtype=np.float32)

        # Fetch user_factors
        user_factors = model.user_factors[user_idx]

        # Compute user's inferred interactions
        Y = model.item_factors
        user_interactions_row = user_factors @ Y.T

        # Get inferred interactions w.r.t. target item
        eval_set_item_indices = np.array([
            interactions_matrix.item_id_to_index.get(item.get_item_id(), -1)
            for item in sample.items
        ], dtype=np.int32)

        # Filter-out previously unseen items
        eval_set_seen_mask = np.array([
            item_idx != -1
            for item_idx in eval_set_item_indices
        ], dtype=bool)

        # Get predicted interactions for the seen items
        predicted_interactions = np.zeros(len(sample.items), dtype=np.float32)
        predicted_interactions[eval_set_seen_mask] = user_interactions_row[eval_set_item_indices[eval_set_seen_mask]]

        # Normalize predictions to [0, 1] using min-max scaling
        pred_min = np.min(predicted_interactions)
        pred_max = np.max(predicted_interactions)
        if pred_min < 0 or pred_max > 1:
            denom = pred_max - pred_min
            if denom == 0:
                predicted_interactions = np.zeros_like(predicted_interactions)
            else:
                predicted_interactions = (predicted_interactions - pred_min) / denom

        # Return the predictions
        return predicted_interactions
