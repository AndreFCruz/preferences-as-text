import logging
import numpy as np
from collections.abc import Collection

from .base import BaseRecommender
from ..generic_data.user import BaseUser
from ..eval_data import (
    UserItemInteractionEvalPoint,
    UserInteractionsEvalPoint,
)


class RandomClassifier(BaseRecommender):
    """A classifier that recommends a random book."""

    def __init__(self, seed: int = 42, **model_kwargs):
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    @property
    def details(self) -> dict:
        """Get the details of the model."""
        return {
            "class_name": self.__class__.__name__,
            "seed": self.seed,
        }

    def fit(self, train_users: list[BaseUser]):
        """Fit the model on the given training users."""
        logging.info(
            f"RandomClassifier received {len(train_users)} users to fit on; "
            "this classifier does not need to be fit; skipping..."
        )

    def predict_proba_item_interaction(self, samples: Collection[UserItemInteractionEvalPoint], **kwargs) -> np.ndarray:
        """Predict the probability of each item being rated."""
        preds = self.rng.random(size=len(samples))
        return preds

    def predict_proba_user_interactions(
        self,
        samples: Collection[UserInteractionsEvalPoint],
        **kwargs,
    ) -> list[np.ndarray]:
        """Predict the probability of each item being rated."""
        return [
            self.rng.random(size=len(user_eval_point.items))
            for user_eval_point in samples
        ]
