"""Tests for evaluation data split hash determinism.

These tests verify that:
1. EvalDataSplit.hash() produces consistent hashes for identical configurations
2. Different configurations produce different hashes
3. The hash captures all relevant configuration parameters
4. DB-level hashes are deterministic based on content
"""

import pytest
from unittest.mock import MagicMock, patch
from typing import Any

from llms_for_md.eval_data.eval_data_split import (
    EvalDataSplit,
    UserInteractionsEvalDataSplit,
)
from llms_for_md.generic_data.db import BaseDB
from llms_for_md.utils.dictionary import hash_dict


class MockInteraction:
    """Minimal mock interaction for testing."""

    def __init__(self, interaction_id: str, item_id: str, rating: float = 4.0):
        self.review_id = interaction_id
        self.item_id = item_id
        self.rating = rating
        self.is_item_rated = True
        self.text = "Sample review text " * 50  # Make it long enough

    def get_interaction_id(self) -> str:
        return self.review_id

    def get_item_id(self) -> str:
        return self.item_id

    def get_rating_value(self) -> float:
        return self.rating

    def get_review_text(self) -> str:
        return self.text

    def delete_review_text(self) -> "MockInteraction":
        new = MockInteraction(self.review_id, self.item_id, self.rating)
        new.text = None
        return new


class MockItem:
    """Minimal mock item for testing."""

    def __init__(self, item_id: str):
        self.item_id = item_id
        self.popularity = 100
        self.reviews = []

    def get_item_id(self) -> str:
        return self.item_id

    def unlink_interactions_from_users(self, users: set) -> None:
        pass


class MockUser:
    """Minimal mock user for testing."""

    def __init__(self, user_id: str, interactions: list[MockInteraction]):
        self.user_id = user_id
        self._interactions_map = {i.review_id: i for i in interactions}
        self.user_type = None
        self.text_profile = None
        self.tags = None
        self.interactions_used_for_text_profile = None
        self.items = []

    def get_user_id(self) -> str:
        return self.user_id

    def get_interactions_sorted(self) -> list[MockInteraction]:
        return list(self._interactions_map.values())

    def split_into_user_profile_and_eval_data(self, min_review_length: int = 0):
        from llms_for_md.generic_data import UserType

        profile_user = MockUser(self.user_id, list(self._interactions_map.values()))
        profile_user.user_type = UserType.PROFILE
        eval_user = MockUser(self.user_id, [])
        eval_user.user_type = UserType.EVAL
        return profile_user, eval_user

    def _populate_helper_attributes(self) -> None:
        pass


class MockDB(BaseDB):
    """Minimal mock database for testing."""

    def __init__(
        self,
        users: dict[str, MockUser],
        items: dict[str, MockItem],
        interactions: dict[str, MockInteraction],
    ):
        super().__init__()
        self._users_map = users
        self._items_map = items
        self._interactions_map = interactions

    def load_items(self, **kwargs) -> dict[str, MockItem]:
        return self._items_map

    def load_interactions(self, **kwargs) -> dict[str, MockInteraction]:
        return self._interactions_map

    def load_users(self, **kwargs) -> dict[str, MockUser]:
        return self._users_map

    def populate_relationships(self, **kwargs) -> None:
        pass


def create_mock_db(
    n_users: int = 10,
    n_items: int = 20,
    interactions_per_user: int = 15,
) -> MockDB:
    """Create a mock database with specified dimensions."""
    items = {f"item_{i}": MockItem(f"item_{i}") for i in range(n_items)}
    interactions = {}
    users = {}

    for u in range(n_users):
        user_interactions = []
        for i in range(interactions_per_user):
            int_id = f"int_{u}_{i}"
            item_id = f"item_{i % n_items}"
            interaction = MockInteraction(int_id, item_id, rating=3.0 + (i % 3))
            interactions[int_id] = interaction
            user_interactions.append(interaction)
        users[f"user_{u}"] = MockUser(f"user_{u}", user_interactions)

    db = MockDB(users, items, interactions)
    # Manually mark as initialized
    db._users_map = users
    db._items_map = items
    db._interactions_map = interactions
    return db


class TestBaseDBHashDeterminism:
    """Tests for BaseDB.hash() determinism."""

    def test_db_hash_is_deterministic(self):
        """Same DB content produces same hash across multiple calls."""
        db = create_mock_db(n_users=5, n_items=10)

        hash1 = db.hash()
        hash2 = db.hash()

        assert hash1 == hash2, "DB hash should be deterministic"

    def test_db_hash_differs_with_different_content(self):
        """Different DB content produces different hashes."""
        db1 = create_mock_db(n_users=5, n_items=10)
        db2 = create_mock_db(n_users=6, n_items=10)  # Different number of users

        assert db1.hash() != db2.hash(), "Different content should produce different hashes"

    def test_db_details_include_id_hashes(self):
        """DB details include hashes of sorted ID lists."""
        db = create_mock_db(n_users=5, n_items=10)
        details = db.details

        assert "user_ids_hash" in details
        assert "item_ids_hash" in details
        assert "interaction_ids_hash" in details

    def test_db_id_hashes_are_deterministic(self):
        """ID hashes are computed from sorted lists for determinism."""
        db = create_mock_db(n_users=5, n_items=10)

        # Compute expected hashes from sorted IDs
        expected_user_hash = hash_dict({"ids": sorted(db.users_map.keys())})
        expected_item_hash = hash_dict({"ids": sorted(db.items_map.keys())})
        expected_interaction_hash = hash_dict({"ids": sorted(db.interactions_map.keys())})

        details = db.details
        assert details["user_ids_hash"] == expected_user_hash
        assert details["item_ids_hash"] == expected_item_hash
        assert details["interaction_ids_hash"] == expected_interaction_hash


class TestEvalDataSplitHashDeterminism:
    """Tests for EvalDataSplit.hash() determinism."""

    def test_hash_is_deterministic_for_same_config(self):
        """Same configuration produces same hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            min_profile_reviews=3,
            min_profile_review_len=100,
            seed=42,
        )

        split2 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            min_profile_reviews=3,
            min_profile_review_len=100,
            seed=42,
        )

        assert split1.hash() == split2.hash()

    def test_hash_ignores_prompting_params(self):
        """Prompting/model/runtime parameters must not affect the split hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            min_profile_reviews=3,
            min_profile_review_len=100,
            seed=42,
            prompting_params={
                "model_max_api_rpm": 100,
                "model_temperature": 0.0,
                "data_shuffle_users": True,
                "item_max_reviews": 3,
            },
        )

        split2 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            min_profile_reviews=3,
            min_profile_review_len=100,
            seed=42,
            prompting_params={
                "model_max_api_rpm": 999,
                "model_temperature": 1.0,
                "data_shuffle_users": False,
                "item_max_reviews": 10,
            },
        )

        # Prompting params are allowed to differ (and should still be visible in details)
        assert split1.details["prompting_params"] != split2.details["prompting_params"]

        # But the split hash must not change.
        assert split1.hash() == split2.hash()

    def test_hash_differs_with_different_seed(self):
        """Different seed produces different hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=123
        )

        assert split1.hash() != split2.hash()

    def test_hash_differs_with_different_test_frac(self):
        """Different test_frac produces different hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.3, validation_frac=0.1, seed=42
        )

        assert split1.hash() != split2.hash()

    def test_hash_differs_with_different_validation_frac(self):
        """Different validation_frac produces different hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.2, seed=42
        )

        assert split1.hash() != split2.hash()

    def test_hash_differs_with_different_min_profile_reviews(self):
        """Different min_profile_reviews produces different hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db, min_profile_reviews=5, seed=42
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db, min_profile_reviews=10, seed=42
        )

        assert split1.hash() != split2.hash()

    def test_details_contain_all_config_params(self):
        """Details dictionary contains all relevant configuration parameters."""
        db = create_mock_db()

        split = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            min_profile_reviews=5,
            min_profile_review_len=100,
            min_eval_nonreview_ratings=10,
            seed=42,
        )

        details = split.details

        assert details["seed"] == 42
        assert details["target_test_frac"] == 0.2
        assert details["target_val_frac"] == 0.1
        assert details["min_profile_reviews"] == 5
        assert details["min_profile_review_len"] == 100
        assert details["min_eval_nonreview_ratings"] == 10
        assert "db_hash" in details

    def test_hash_unchanged_when_n_users_none(self):
        """Default n_test_users=None / n_validation_users=None must not change the hash."""
        db = create_mock_db()

        # Without explicit n_*_users (default None)
        split_default = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42,
        )

        # Explicitly passing None
        split_explicit_none = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1,
            n_test_users=None, n_validation_users=None, seed=42,
        )

        assert split_default.hash() == split_explicit_none.hash()

    def test_hash_details_exclude_n_users_when_none(self):
        """hash_details must not contain n_test_users / n_validation_users when None."""
        db = create_mock_db()

        split = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42,
        )
        hd = split.hash_details
        assert "n_test_users" not in hd
        assert "n_validation_users" not in hd

    def test_hash_details_include_n_users_when_set(self):
        """hash_details must contain n_test_users / n_validation_users when non-None."""
        db = create_mock_db()

        split = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1,
            n_test_users=50, n_validation_users=30, seed=42,
        )
        hd = split.hash_details
        assert hd["n_test_users"] == 50
        assert hd["n_validation_users"] == 30

    def test_hash_differs_with_different_n_test_users(self):
        """Different n_test_users produces different hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1,
            n_test_users=50, seed=42,
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1,
            n_test_users=100, seed=42,
        )

        assert split1.hash() != split2.hash()

    def test_hash_differs_with_different_n_validation_users(self):
        """Different n_validation_users produces different hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1,
            n_validation_users=30, seed=42,
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1,
            n_validation_users=60, seed=42,
        )

        assert split1.hash() != split2.hash()

    def test_hash_differs_when_n_test_users_set_vs_none(self):
        """Setting n_test_users produces a different hash than the default None."""
        db = create_mock_db()

        split_none = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42,
        )
        split_set = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1,
            n_test_users=50, seed=42,
        )

        assert split_none.hash() != split_set.hash()


class TestGenerationHashDeterminism:
    """Tests for EvalDataSplit.generation_hash() determinism."""

    def test_generation_hash_includes_split_hash(self):
        """Generation hash extends the split hash."""
        db = create_mock_db()

        split = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42
        )

        gen_details = split.generation_details(
            n_users=100,
            shuffle_users=True,
            label_prevalence=0.2,
        )

        # Should contain both split details and generation params
        assert "seed" in gen_details  # From split details
        assert "generation_params" in gen_details
        assert gen_details["generation_params"]["n_users"] == 100

    def test_generation_hash_ignores_model_prompting_params(self):
        """Runtime/model prompting params must not affect generation hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            seed=42,
            prompting_params={
                "model_temperature": 0.0,
                "model_max_api_rpm": 100,
                "item_max_reviews": 3,
            },
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            seed=42,
            prompting_params={
                "model_temperature": 1.0,
                "model_max_api_rpm": 999,
                "item_max_reviews": 3,
            },
        )

        assert split1.hash() == split2.hash()
        assert split1.generation_hash(n_users=100, label_prevalence=0.2) == split2.generation_hash(
            n_users=100, label_prevalence=0.2
        )

    def test_generation_hash_changes_with_prompt_shaping_params(self):
        """Prompt text shaping params should affect generation hash."""
        db = create_mock_db()

        split1 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            seed=42,
            prompting_params={"item_max_reviews": 3},
        )
        split2 = UserInteractionsEvalDataSplit(
            db=db,
            test_frac=0.2,
            validation_frac=0.1,
            seed=42,
            prompting_params={"item_max_reviews": 10},
        )

        assert split1.hash() == split2.hash()
        assert split1.generation_hash(n_users=100, label_prevalence=0.2) != split2.generation_hash(
            n_users=100, label_prevalence=0.2
        )

    def test_generation_hash_differs_with_different_gen_params(self):
        """Different generation params produce different generation hashes."""
        db = create_mock_db()

        split = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42
        )

        hash1 = split.generation_hash(n_users=100, label_prevalence=0.2)
        hash2 = split.generation_hash(n_users=200, label_prevalence=0.2)

        assert hash1 != hash2

    def test_generation_hash_same_for_same_params(self):
        """Same generation params produce same generation hash."""
        db = create_mock_db()

        split = UserInteractionsEvalDataSplit(
            db=db, test_frac=0.2, validation_frac=0.1, seed=42
        )

        hash1 = split.generation_hash(n_users=100, label_prevalence=0.2)
        hash2 = split.generation_hash(n_users=100, label_prevalence=0.2)

        assert hash1 == hash2

    def test_generation_details_parameters(self):
        """generation_details takes exactly the generation parameters, in this order."""
        code = UserInteractionsEvalDataSplit.generation_details.__code__
        n_params = code.co_argcount + code.co_kwonlyargcount
        assert code.co_varnames[:n_params] == (
            "self", "n_users", "shuffle_users", "label_prevalence", "sampling_strategy",
            "popularity_stratified_n_bins", "popularity_weighted_temperature",
            "filter_users_without_profiles", "eval_split")


class TestHashDictDeterminism:
    """Tests for hash_dict utility function."""

    def test_hash_dict_is_deterministic(self):
        """Same dict produces same hash."""
        d = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}

        hash1 = hash_dict(d)
        hash2 = hash_dict(d)

        assert hash1 == hash2

    def test_hash_dict_ignores_key_order(self):
        """Dict hashing is independent of key insertion order."""
        d1 = {"a": 1, "b": 2, "c": 3}
        d2 = {"c": 3, "b": 2, "a": 1}

        assert hash_dict(d1) == hash_dict(d2)

    def test_hash_dict_different_for_different_content(self):
        """Different content produces different hashes."""
        d1 = {"a": 1, "b": 2}
        d2 = {"a": 1, "b": 3}

        assert hash_dict(d1) != hash_dict(d2)

    def test_hash_dict_handles_nested_dicts(self):
        """Nested dicts are hashed deterministically."""
        d = {"outer": {"inner": {"deep": 42}}}

        hash1 = hash_dict(d)
        hash2 = hash_dict(d)

        assert hash1 == hash2

    def test_hash_dict_handles_lists(self):
        """Lists within dicts are hashed correctly."""
        d = {"items": [1, 2, 3, 4, 5]}

        hash1 = hash_dict(d)
        hash2 = hash_dict(d)

        assert hash1 == hash2

    def test_hash_dict_list_order_matters(self):
        """List order affects hash (lists are not sorted)."""
        d1 = {"items": [1, 2, 3]}
        d2 = {"items": [3, 2, 1]}

        assert hash_dict(d1) != hash_dict(d2)
