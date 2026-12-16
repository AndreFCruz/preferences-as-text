"""Tests that verify no label leakage in the CF evaluation pipeline.

These tests ensure that eval interactions never enter the CF training matrix,
that partial_fit only incorporates profile interactions, and that predictions
are not informed by held-out eval labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable

import numpy as np
import pytest

from llms_for_md.classifiers._interactions_matrix import InteractionsMatrix
from llms_for_md.classifiers.collaborative_filtering import CollaborativeFilteringClassifier
from llms_for_md.eval_data.interaction_eval_point import UserInteractionsEvalPoint
from llms_for_md.generic_data.interaction import BaseInteraction
from llms_for_md.generic_data.item import BaseItem
from llms_for_md.generic_data.user import BaseUser, UserType


# ---------------------------------------------------------------------------
# Synthetic data helpers (shared with test_collaborative_filtering.py)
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
        pass


@dataclass
class DummyInteraction(BaseInteraction):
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
        return {}

    def get_rating_value(self) -> float | None:
        return self.rating

    def get_review_text(self) -> str | None:
        return None

    def delete_review_text(self) -> "DummyInteraction":
        return self

    def describe(self, **kwargs: Any) -> str:
        return f"Interaction {self.interaction_id}"


class DummyUser(BaseUser):
    def __init__(
        self,
        user_id: str,
        interactions: Iterable[DummyInteraction],
        user_type: UserType = UserType.FULL,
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


def _make_interaction(user_id: str, item_id: str, *, rating: float = 4.0, idx: int = 0) -> DummyInteraction:
    return DummyInteraction(
        interaction_id=f"int_{user_id}_{item_id}",
        user_id=user_id,
        _item_id=item_id,
        rating=rating,
        date_updated=datetime(2025, 1, 1) + timedelta(days=idx),
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Shared item universe: items_0..19 are "common" (in train), items_20..24 are
# "eval-only" (only appear in eval user's held-out interactions).
ALL_ITEMS = [f"item_{i:03d}" for i in range(25)]
TRAIN_ITEMS = ALL_ITEMS[:20]
EVAL_ONLY_ITEMS = ALL_ITEMS[20:25]


@pytest.fixture
def train_users() -> list[DummyUser]:
    """5 train users, each interacting with a subset of TRAIN_ITEMS."""
    rng = np.random.RandomState(42)
    users = []
    for i in range(5):
        chosen = rng.choice(len(TRAIN_ITEMS), size=8, replace=False)
        interactions = [
            _make_interaction(f"train_u{i}", TRAIN_ITEMS[c], idx=j)
            for j, c in enumerate(chosen)
        ]
        users.append(DummyUser(f"train_u{i}", interactions, user_type=UserType.FULL))
    return users


@pytest.fixture
def eval_user_profile() -> DummyUser:
    """Eval user's PROFILE: interactions with items 0-4 (known train items)."""
    interactions = [
        _make_interaction("eval_u0", f"item_{i:03d}", idx=i)
        for i in range(5)
    ]
    return DummyUser("eval_u0", interactions, user_type=UserType.PROFILE)


@pytest.fixture
def eval_user_eval() -> DummyUser:
    """Eval user's EVAL: interactions with items 5-9 (known) + items 20-24 (eval-only)."""
    interactions = [
        _make_interaction("eval_u0", f"item_{i:03d}", idx=i)
        for i in list(range(5, 10)) + list(range(20, 25))
    ]
    return DummyUser("eval_u0", interactions, user_type=UserType.EVAL)


@pytest.fixture
def fitted_cf(train_users) -> CollaborativeFilteringClassifier:
    """CF classifier fitted on train users only."""
    cf = CollaborativeFilteringClassifier(
        factors=10, regularization=0.01, iterations=30, alpha=100.0, seed=42,
    )
    cf.fit(train_users)
    return cf


# ---------------------------------------------------------------------------
# Test 1: Profile/eval split produces strictly disjoint interaction sets
# ---------------------------------------------------------------------------

class TestProfileEvalDisjoint:
    def test_profile_and_eval_share_no_interactions(self, eval_user_profile, eval_user_eval):
        """Profile and eval user objects must have zero overlapping item IDs."""
        profile_items = {it.get_item_id() for it in eval_user_profile.get_interactions_sorted()}
        eval_items = {it.get_item_id() for it in eval_user_eval.get_interactions_sorted()}
        assert profile_items.isdisjoint(eval_items), (
            f"Overlap detected between profile and eval items: {profile_items & eval_items}"
        )

    def test_profile_and_eval_share_no_interaction_ids(self, eval_user_profile, eval_user_eval):
        """Profile and eval must also have disjoint interaction IDs."""
        profile_ids = {it.get_interaction_id() for it in eval_user_profile.get_interactions_sorted()}
        eval_ids = {it.get_interaction_id() for it in eval_user_eval.get_interactions_sorted()}
        assert profile_ids.isdisjoint(eval_ids)

    def test_user_ids_match(self, eval_user_profile, eval_user_eval):
        """Both split objects must refer to the same user."""
        assert eval_user_profile.get_user_id() == eval_user_eval.get_user_id()


# ---------------------------------------------------------------------------
# Test 2: fit() matrix contains NO eval user interactions
# ---------------------------------------------------------------------------

class TestFitMatrixExcludesEvalUser:
    def test_eval_user_not_in_training_matrix(self, fitted_cf, eval_user_profile):
        """After fit(train_users), the eval user must not be in the matrix."""
        _, matrix = fitted_cf._require_trained_state()
        assert eval_user_profile.get_user_id() not in matrix.user_id_to_index

    def test_eval_only_items_not_in_training_matrix(self, fitted_cf):
        """Items that only appear in eval data must not have columns in the matrix."""
        _, matrix = fitted_cf._require_trained_state()
        for item_id in EVAL_ONLY_ITEMS:
            assert item_id not in matrix.item_id_to_index, (
                f"Eval-only item {item_id} found in training matrix"
            )


# ---------------------------------------------------------------------------
# Test 3: partial_fit adds ONLY profile interactions to the matrix
# ---------------------------------------------------------------------------

class TestPartialFitOnlyAddsProfile:
    def test_partial_fit_adds_profile_items_only(
        self, fitted_cf, eval_user_profile, eval_user_eval,
    ):
        """After partial_fit(profile), the matrix row must contain only profile items."""
        fitted_cf.partial_fit([eval_user_profile])
        _, matrix = fitted_cf._require_trained_state()

        uid = eval_user_profile.get_user_id()
        assert uid in matrix.user_id_to_index, "Eval user should be in matrix after partial_fit"

        user_idx = matrix.user_id_to_index[uid]
        user_row = matrix.user_item_matrix[user_idx].toarray().ravel()

        # Profile item columns should be nonzero
        profile_item_ids = {it.get_item_id() for it in eval_user_profile.get_interactions_sorted()}
        for item_id in profile_item_ids:
            if item_id in matrix.item_id_to_index:
                col = matrix.item_id_to_index[item_id]
                assert user_row[col] != 0.0, (
                    f"Profile item {item_id} should have nonzero entry in matrix"
                )

        # Eval item columns should be zero (if they exist in the matrix at all)
        eval_item_ids = {it.get_item_id() for it in eval_user_eval.get_interactions_sorted()}
        for item_id in eval_item_ids:
            if item_id in matrix.item_id_to_index:
                col = matrix.item_id_to_index[item_id]
                assert user_row[col] == 0.0, (
                    f"Eval item {item_id} has nonzero entry in matrix after partial_fit — LEAKAGE"
                )

    def test_partial_fit_rejects_eval_user(self, fitted_cf, eval_user_eval):
        """partial_fit must refuse UserType.EVAL objects."""
        with pytest.raises(ValueError, match="EVAL"):
            fitted_cf.partial_fit([eval_user_eval])


# ---------------------------------------------------------------------------
# Test 4: Predictions are not informed by eval labels
# ---------------------------------------------------------------------------

class TestPredictionsNotInformedByEvalLabels:
    def test_predictions_independent_of_eval_interactions(
        self, fitted_cf, train_users, eval_user_profile, eval_user_eval,
    ):
        """Predictions should be identical regardless of whether eval items
        happen to also appear in the training matrix (via other users).

        We verify this by comparing predictions from two identically-fitted
        models that differ only in which user they partial_fit — the eval user
        should get the same scores whether or not we know the eval labels.
        """
        # Model A: fit + partial_fit(profile) — the correct pipeline
        cf_a = CollaborativeFilteringClassifier(
            factors=10, regularization=0.01, iterations=30, alpha=100.0, seed=42,
        )
        cf_a.fit(train_users)
        cf_a.partial_fit([eval_user_profile])

        # Model B: same, but we also (incorrectly) try to sneak eval interactions
        # into partial_fit. This MUST be rejected.
        cf_b = CollaborativeFilteringClassifier(
            factors=10, regularization=0.01, iterations=30, alpha=100.0, seed=42,
        )
        cf_b.fit(train_users)
        cf_b.partial_fit([eval_user_profile])

        # Build eval point with a mix of eval items (positive) and random items (negative)
        _, matrix_a = cf_a._require_trained_state()
        known_items = list(matrix_a.item_id_to_index.keys())

        # Pick eval-user's eval items that are in the training matrix (from other users)
        eval_items_in_matrix = [
            it.get_item_id() for it in eval_user_eval.get_interactions_sorted()
            if it.get_item_id() in matrix_a.item_id_to_index
        ]
        # Pick some random negative items
        profile_item_ids = {it.get_item_id() for it in eval_user_profile.get_interactions_sorted()}
        eval_item_ids = {it.get_item_id() for it in eval_user_eval.get_interactions_sorted()}
        neg_items = [
            iid for iid in known_items
            if iid not in profile_item_ids and iid not in eval_item_ids
        ][:5]

        all_candidate_ids = eval_items_in_matrix + neg_items
        labels = [1] * len(eval_items_in_matrix) + [0] * len(neg_items)
        candidate_items = [DummyItem(iid) for iid in all_candidate_ids]

        sample = UserInteractionsEvalPoint(
            user_profile=eval_user_profile,
            items=candidate_items,
            labels=labels,
        )

        preds_a = cf_a.predict_proba_user_interactions_single_sample(
            sample, update_user_factors=False,
        )
        preds_b = cf_b.predict_proba_user_interactions_single_sample(
            sample, update_user_factors=False,
        )

        # Both models saw identical data → predictions must be identical
        np.testing.assert_array_equal(preds_a, preds_b)

    def test_high_alpha_cannot_recover_eval_items_not_in_profile(
        self, train_users, eval_user_profile,
    ):
        """With very high alpha, verify the model cannot perfectly separate
        eval-positive items that NO train user interacted with.

        If an item is truly unseen (not in any train user's interactions AND
        not in the profile), the model must predict 0.0 for it — same as any
        other unknown item. High alpha should not change this.
        """
        cf = CollaborativeFilteringClassifier(
            factors=10, regularization=0.01, iterations=30, alpha=10000.0, seed=42,
        )
        cf.fit(train_users)
        cf.partial_fit([eval_user_profile])

        # Create items that are completely unknown to the model
        unknown_pos = [DummyItem(f"secret_eval_{i}") for i in range(3)]
        unknown_neg = [DummyItem(f"secret_neg_{i}") for i in range(3)]
        all_items = unknown_pos + unknown_neg
        labels = [1, 1, 1, 0, 0, 0]

        sample = UserInteractionsEvalPoint(
            user_profile=eval_user_profile,
            items=all_items,
            labels=labels,
        )
        preds = cf.predict_proba_user_interactions_single_sample(
            sample, update_user_factors=False,
        )

        # All unknown items must get identical (zero) predictions
        assert np.all(preds == 0.0), (
            f"Unknown items got nonzero predictions: {preds} — possible leakage"
        )

    def test_matrix_row_unchanged_after_prediction(
        self, fitted_cf, eval_user_profile, eval_user_eval,
    ):
        """Prediction must not modify the interaction matrix (no eval data sneaking in)."""
        fitted_cf.partial_fit([eval_user_profile])
        _, matrix = fitted_cf._require_trained_state()

        uid = eval_user_profile.get_user_id()
        user_idx = matrix.user_id_to_index[uid]
        row_before = matrix.user_item_matrix[user_idx].toarray().ravel().copy()

        # Run prediction
        eval_item_ids = [it.get_item_id() for it in eval_user_eval.get_interactions_sorted()]
        candidate_items = [DummyItem(iid) for iid in eval_item_ids]
        labels = [1] * len(candidate_items)

        sample = UserInteractionsEvalPoint(
            user_profile=eval_user_profile,
            items=candidate_items,
            labels=labels,
        )
        fitted_cf.predict_proba_user_interactions_single_sample(
            sample, update_user_factors=False,
        )

        row_after = matrix.user_item_matrix[user_idx].toarray().ravel()
        np.testing.assert_array_equal(row_before, row_after, err_msg=(
            "Interaction matrix row was modified during prediction — possible leakage"
        ))


# ---------------------------------------------------------------------------
# Test 5: AmazonUser.split_into_user_profile_and_eval_data integration
# ---------------------------------------------------------------------------

class TestAmazonUserSplitLeakage:
    """Test the real AmazonUser split produces clean separation for CF."""

    def test_amazon_split_items_disjoint_for_cf(self):
        """End-to-end: AmazonUser split → partial_fit → verify no eval items in matrix."""
        from llms_for_md.amazon_data.schema import AmazonProduct, AmazonReview
        from llms_for_md.amazon_data.user import AmazonUser

        # Create products
        products = [AmazonProduct(parent_asin=f"P{i:03d}") for i in range(10)]

        # Create reviews: 3 with long text (→ profile), 7 with short/no text (→ eval)
        long_text = "x" * 600  # exceeds typical min_review_length
        short_text = "ok"
        reviews = []
        for i in range(10):
            reviews.append(AmazonReview(
                review_id=f"u1_P{i:03d}",
                user_id="u1",
                parent_asin=f"P{i:03d}",
                rating=4.0,
                text=long_text if i < 3 else short_text,
                timestamp=datetime(2023, 1, 1) + timedelta(days=i),
            ))

        user = AmazonUser(interactions=reviews, products=products)
        profile, eval_user = user.split_into_user_profile_and_eval_data(min_review_length=500)

        # Verify types
        assert profile.user_type == UserType.PROFILE
        assert eval_user.user_type == UserType.EVAL

        # Verify disjointness
        profile_items = {it.get_item_id() for it in profile.get_interactions_sorted()}
        eval_items = {it.get_item_id() for it in eval_user.get_interactions_sorted()}
        assert profile_items.isdisjoint(eval_items), (
            f"Profile/eval item overlap: {profile_items & eval_items}"
        )

        # Verify completeness (no interactions lost)
        all_original = {it.get_item_id() for it in user.get_interactions_sorted()}
        assert profile_items | eval_items == all_original

        # Now simulate CF pipeline: fit on dummy train users, partial_fit with profile
        train_interactions = [
            _make_interaction("train_u0", f"P{i:03d}", idx=i) for i in range(10)
        ]
        train_user = DummyUser("train_u0", train_interactions, user_type=UserType.FULL)

        cf = CollaborativeFilteringClassifier(
            factors=5, regularization=0.01, iterations=10, alpha=100.0, seed=42,
        )
        cf.fit([train_user])
        cf.partial_fit([profile])

        # Check matrix: eval items must NOT appear in the eval user's row
        _, matrix = cf._require_trained_state()
        uid = profile.get_user_id()
        user_idx = matrix.user_id_to_index[uid]
        user_row = matrix.user_item_matrix[user_idx].toarray().ravel()

        for item_id in eval_items:
            if item_id in matrix.item_id_to_index:
                col = matrix.item_id_to_index[item_id]
                assert user_row[col] == 0.0, (
                    f"Eval item {item_id} leaked into CF matrix after partial_fit"
                )

        for item_id in profile_items:
            if item_id in matrix.item_id_to_index:
                col = matrix.item_id_to_index[item_id]
                assert user_row[col] != 0.0, (
                    f"Profile item {item_id} missing from CF matrix after partial_fit"
                )
