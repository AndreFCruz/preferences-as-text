import abc
import logging
from typing import Collection, Any

import numpy as np

from ..generic_data.user import BaseUser
from ..eval_data import (
    EvalPoint,
    UserItemInteractionEvalPoint,
    UserInteractionsEvalPoint,
)


class BaseClassifier(abc.ABC):
    """An abstract base class for classifiers."""

    @property
    @abc.abstractmethod
    def details(self) -> dict[str, Any]:
        """Get the details of the classifier."""
        raise NotImplementedError("Subclasses must implement details property")

    @abc.abstractmethod
    def fit(
        self,
        samples: Collection,
        **kwargs,
    ) -> None:
        """Fit the classifier on the given samples."""
        raise NotImplementedError("Subclasses must implement fit()")

    @abc.abstractmethod
    def predict_proba(
        self,
        samples: Collection[EvalPoint],
        batch_size: int = 250,
        **kwargs,
    ) -> np.ndarray:
        """Predict the probability of each option being chosen."""
        raise NotImplementedError("Subclasses must implement predict_proba()")


class BaseRecommender(BaseClassifier):
    """A base classifier for recommendation systems."""

    @abc.abstractmethod
    def fit(self, train_users: list[BaseUser]):
        """Fit the classifier on the given training users."""
        raise NotImplementedError("fit not implemented")

    def predict_proba(
        self,
        samples: Collection[EvalPoint],
        **kwargs,
    ) -> np.ndarray | list[np.ndarray]:
        """Predict scores for each sample."""
        if len(samples) == 0:
            logging.warning("predict_proba: No samples provided; returning empty array")
            return np.array([], dtype=np.float32)

        example_sample = samples[0]
        if isinstance(example_sample, UserInteractionsEvalPoint):
            return self.predict_proba_user_interactions(samples, **kwargs)
        elif isinstance(example_sample, UserItemInteractionEvalPoint):
            return self.predict_proba_item_interaction(samples, **kwargs)
        else:
            raise ValueError(f"Unsupported sample type: {type(example_sample)}")

    @abc.abstractmethod
    def predict_proba_user_interactions(
        self,
        samples: Collection[UserInteractionsEvalPoint],
        **kwargs,
    ) -> list[np.ndarray]:
        """Predict the probability of each item being interacted with for each given user."""
        raise NotImplementedError("predict_proba_user_interactions not implemented")

    @abc.abstractmethod
    def predict_proba_item_interaction(
        self,
        samples: Collection[UserItemInteractionEvalPoint],
        **kwargs,
    ) -> np.ndarray:
        """Predict the probability of each item being interacted with."""
        raise NotImplementedError("predict_proba_item_interaction not implemented")
