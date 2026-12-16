"""Unit tests for CollaborativeFilteringClassifier and InteractionsMatrix."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable

import numpy as np
import pytest

from llms_for_md.classifiers._interactions_matrix import InteractionsMatrix
from llms_for_md.classifiers.collaborative_filtering import CollaborativeFilteringClassifier
from llms_for_md.generic_data.interaction import BaseInteraction
from llms_for_md.generic_data.item import BaseItem
from llms_for_md.generic_data.user import BaseUser, UserType


# ---------------------------------------------------------------------------
# Test fixtures: synthetic data classes
# ---------------------------------------------------------------------------


@dataclass
class DummyItem(BaseItem):
    _item_id: str
    details: dict[str, Any] | None = None

    def get_item_id(self) -> str:
        return self._item_id

    def get_details(self) -> dict[str, Any]:
        return self.details or {}

    def describe(self, **kwargs: Any) -> str:
        return f"Item {self._item_id}"

    def unlink_interactions_from_users(self, users: set[str] | list[str]) -> None:
        raise NotImplementedError


@dataclass
class RatedDummyInteraction(BaseInteraction):
    """A test interaction with a configurable rating value."""
    interaction_id: str
    user_id: str
    _item_id: str
    rating: float | None = None
    date_updated: datetime | None = None

    def get_interaction_id(self) -> str:
        return self.interaction_id

    def get_user_id(self) -> str:
        return self.user_id

    def get_item_id(self) -> str:
        return self._item_id

    def get_date_updated(self) -> datetime | None:
        return self.date_updated

    def get_details(self) -> dict[str, Any]:
        return {"interaction_id": self.interaction_id}

    def get_rating_value(self) -> float | None:
        return self.rating

    def get_review_text(self) -> str | None:
        return None

    def delete_review_text(self) -> "RatedDummyInteraction":
        return self

    def describe(self, **kwargs: Any) -> str:
        return f"Interaction {self.interaction_id}"


class DummyUser(BaseUser):
    def __init__(
        self,
        user_id: str,
        interactions: Iterable[RatedDummyInteraction],
        user_type: UserType = UserType.PROFILE,
    ) -> None:
        super().__init__(user_type=user_type)
        self._user_id = user_id
        self._interactions = list(interactions)

    def get_user_id(self) -> str:
        return self._user_id

    def get_interactions_sorted(self) -> list:
        return list(self._interactions)

    def get_items(self) -> list:
        return []

    def describe(self, **kwargs: Any) -> str:
        return f"User {self._user_id}"

    def split_interactions_on_date(self, cutoff_date: datetime) -> tuple[list, list]:
        before = [i for i in self._interactions if i.date_updated and i.date_updated <= cutoff_date]
        after = [i for i in self._interactions if not i.date_updated or i.date_updated > cutoff_date]
        return before, after


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_interaction(user_id: str, item_id: str, rating: float | None, idx: int) -> RatedDummyInteraction:
    return RatedDummyInteraction(
        interaction_id=f"int_{user_id}_{item_id}_{idx}",
        user_id=user_id,
        _item_id=item_id,
        rating=rating,
        date_updated=datetime(2025, 1, 1) + timedelta(days=idx),
    )


def make_synthetic_dataset(
    n_train: int = 5,
    n_eval: int = 3,
    n_items: int = 20,
    interactions_per_user: int = 6,
    seed: int = 42,
) -> tuple[list[DummyUser], list[DummyUser], list[str]]:
    """Create synthetic train (FULL) and eval (PROFILE) users with positive ratings.

    Returns (train_users, eval_users, all_item_ids).
    """
    rng = np.random.RandomState(seed)
    item_ids = [f"item_{i:03d}" for i in range(n_items)]

    def _make_user(uid: str, utype: UserType) -> DummyUser:
        chosen = rng.choice(n_items, size=min(interactions_per_user, n_items), replace=False)
        interactions = [
            _make_interaction(uid, item_ids[idx], rating=float(rng.randint(1, 6)), idx=i)
            for i, idx in enumerate(chosen)
        ]
        return DummyUser(uid, interactions, user_type=utype)

    train_users = [_make_user(f"train_u{i}", UserType.FULL) for i in range(n_train)]
    eval_users = [_make_user(f"eval_u{i}", UserType.PROFILE) for i in range(n_eval)]
    return train_users, eval_users, item_ids


@pytest.fixture
def synthetic_dataset():
    return make_synthetic_dataset()


@pytest.fixture
def fitted_cf(synthetic_dataset):
    """Return a fitted CF classifier and the dataset."""
    train_users, eval_users, item_ids = synthetic_dataset
    cf = CollaborativeFilteringClassifier(factors=10, regularization=0.01, iterations=10, seed=42)
    cf.fit(train_users)
    return cf, train_users, eval_users, item_ids


# ---------------------------------------------------------------------------
# get_interaction_strength with None ratings
# ---------------------------------------------------------------------------


class TestBug1InteractionStrength:
    def test_none_rating_returns_zero(self):
        interaction = _make_interaction("u", "i", rating=None, idx=0)
        assert InteractionsMatrix.get_interaction_strength(interaction) == 0.0

    def test_positive_rating_returns_one(self):
        interaction = _make_interaction("u", "i", rating=4.0, idx=0)
        assert InteractionsMatrix.get_interaction_strength(interaction) == 1.0

    def test_zero_rating_returns_zero(self):
        interaction = _make_interaction("u", "i", rating=0.0, idx=0)
        assert InteractionsMatrix.get_interaction_strength(interaction) == 0.0

    def test_negative_rating_returns_zero(self):
        interaction = _make_interaction("u", "i", rating=-1.0, idx=0)
        assert InteractionsMatrix.get_interaction_strength(interaction) == 0.0

    def test_construct_from_users_with_none_ratings(self):
        """Building an InteractionsMatrix from users with None ratings should not crash."""
        interactions = [
            _make_interaction("u0", "item_a", rating=None, idx=0),
            _make_interaction("u0", "item_b", rating=3.0, idx=1),
        ]
        user = DummyUser("u0", interactions, user_type=UserType.FULL)
        matrix = InteractionsMatrix.construct_from_users([user])
        # item_a has None rating -> 0.0, item_b has rating 3.0 -> 1.0
        assert matrix.user_item_matrix.shape == (1, 2)


# ---------------------------------------------------------------------------
# Division by zero in min-max normalization
# ---------------------------------------------------------------------------


class TestBug2Normalization:
    def test_all_unseen_items_no_nan(self, fitted_cf):
        """When all candidate items are unseen, predictions should be 0.0, not NaN."""
        cf, _, eval_users, _ = fitted_cf
        from llms_for_md.eval_data.interaction_eval_point import UserInteractionsEvalPoint

        # Fold in the eval user first
        user = eval_users[0]
        cf.fold_in_new_user_interactions(user)

        # Create eval point with items that don't exist in training
        unknown_items = [DummyItem(f"unknown_{i}") for i in range(5)]
        sample = UserInteractionsEvalPoint(
            user_profile=user,
            items=unknown_items,
            labels=[1, 0, 0, 0, 0],
        )
        preds = cf.predict_proba_user_interactions_single_sample(sample, update_user_factors=False)
        assert not np.any(np.isnan(preds)), f"Got NaN predictions: {preds}"
        assert not np.any(np.isinf(preds)), f"Got Inf predictions: {preds}"
        np.testing.assert_array_equal(preds, np.zeros(5, dtype=np.float32))

    def test_normal_range_predictions(self, fitted_cf):
        """Predictions for known items should be in [0, 1]."""
        cf, train_users, eval_users, _ = fitted_cf
        from llms_for_md.eval_data.interaction_eval_point import UserInteractionsEvalPoint

        user = eval_users[0]
        cf.fold_in_new_user_interactions(user)

        # Use items from training set
        _, interactions_matrix = cf._require_trained_state()
        known_item_ids = list(interactions_matrix.item_id_to_index.keys())[:5]
        known_items = [DummyItem(iid) for iid in known_item_ids]

        sample = UserInteractionsEvalPoint(
            user_profile=user,
            items=known_items,
            labels=[1] * len(known_items),
        )
        preds = cf.predict_proba_user_interactions_single_sample(sample, update_user_factors=False)
        assert np.all(preds >= 0.0), f"Predictions below 0: {preds}"
        assert np.all(preds <= 1.0), f"Predictions above 1: {preds}"


# ---------------------------------------------------------------------------
# Fold-in refactor tests
# ---------------------------------------------------------------------------


class TestFoldIn:
    def test_fold_in_returns_nonzero_factors(self, fitted_cf):
        cf, _, eval_users, _ = fitted_cf
        factors = cf.fold_in_new_user_interactions(eval_users[0])
        assert isinstance(factors, np.ndarray)
        assert factors.shape == (10,)  # factors=10 in fixture
        assert not np.allclose(factors, 0.0), "Folded-in factors should not be all zeros"

    def test_fold_in_user_no_known_items(self, fitted_cf):
        """User with only unknown items gets zero factors."""
        cf, _, _, _ = fitted_cf
        interactions = [_make_interaction("new_u", "totally_unknown_item", rating=5.0, idx=0)]
        user = DummyUser("new_u", interactions, user_type=UserType.PROFILE)
        factors = cf.fold_in_new_user_interactions(user)
        np.testing.assert_array_equal(factors, np.zeros(10, dtype=np.float32))

    def test_fold_in_updates_interactions_matrix(self, fitted_cf):
        cf, _, eval_users, _ = fitted_cf
        user = eval_users[0]
        cf.fold_in_new_user_interactions(user)
        _, interactions_matrix = cf._require_trained_state()
        assert user.get_user_id() in interactions_matrix.user_id_to_index

    def test_fold_in_rejects_eval_user(self, fitted_cf):
        cf, _, _, _ = fitted_cf
        interactions = [_make_interaction("e_u", "item_000", rating=3.0, idx=0)]
        user = DummyUser("e_u", interactions, user_type=UserType.EVAL)
        with pytest.raises(ValueError, match="PROFILE"):
            cf.fold_in_new_user_interactions(user)

    def test_partial_fit_multiple_users(self, fitted_cf):
        cf, _, eval_users, _ = fitted_cf
        cf.partial_fit(eval_users)
        model, interactions_matrix = cf._require_trained_state()
        for user in eval_users:
            uid = user.get_user_id()
            assert uid in interactions_matrix.user_id_to_index
            idx = interactions_matrix.user_id_to_index[uid]
            factors = model.user_factors[idx]
            assert not np.allclose(factors, 0.0), f"User {uid} has zero factors after partial_fit"

    def test_fold_in_idempotent(self, fitted_cf):
        """Folding in the same user twice should produce the same factors."""
        cf, _, eval_users, _ = fitted_cf
        user = eval_users[0]
        factors_1 = cf.fold_in_new_user_interactions(user).copy()
        factors_2 = cf.fold_in_new_user_interactions(user).copy()
        np.testing.assert_allclose(factors_1, factors_2, atol=1e-6)


# ---------------------------------------------------------------------------
# Equivalence test: old formula vs new partial_fit_users
# ---------------------------------------------------------------------------


class TestFoldInEquivalence:
    def test_old_formula_matches_partial_fit_users(self, fitted_cf):
        """For alpha=1.0 and unary feedback (all c_i=1.0), the old simplified
        formula u = solve(Y^T Y + lambda*I, r@Y) should produce identical
        factors to implicit's partial_fit_users (which uses the full ALS formula).

        Since (c_i - 1) = 0 for c_i = 1.0, the extra term vanishes and
        the formulas are mathematically equivalent.
        """
        cf, _, eval_users, _ = fitted_cf
        model, interactions_matrix = cf._require_trained_state()

        user = eval_users[0]

        # -- Compute factors using the OLD formula --
        user_interactions_row = interactions_matrix.construct_user_interactions_row(user)
        item_indices = np.where(
            user_interactions_row != InteractionsMatrix.MISSING_INTERACTION
        )[0]
        values = user_interactions_row[item_indices]

        Y = model.item_factors
        reg = cf._model_kwargs["regularization"]
        YtY_reg = Y.T @ Y + reg * np.eye(Y.shape[1])

        rY = np.zeros(Y.shape[1], dtype=np.float32)
        for item_idx, interaction_value in zip(item_indices, values):
            rY += interaction_value * Y[item_idx]

        old_factors = np.linalg.solve(YtY_reg, rY)

        # -- Compute factors using the NEW code (partial_fit_users) --
        new_factors = cf.fold_in_new_user_interactions(user)

        np.testing.assert_allclose(
            old_factors, new_factors, atol=1e-5,
            err_msg="Old manual ALS formula and implicit's partial_fit_users should agree "
                    "for unary feedback with alpha=1.0",
        )
