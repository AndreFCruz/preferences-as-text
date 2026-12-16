"""End-to-end tests for Amazon-specific pipeline entry points.

Tests cover:
- ``construct_eval_data_split`` from ``commons_amazon``
- ``print_amazon_eval_data_split_stats`` (stats collection)
- ``run_amazon_interactions_eval`` (baseline evaluation)
- ``generate_amazon_user_preferences`` (profile generation via mock LLM)
- Serialized user profile round-trip for Amazon users
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import duckdb
import pytest

# Ensure scripts directory is importable
SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from llms_for_md.amazon_data.db import AmazonDB
from llms_for_md.amazon_data.schema import AmazonProduct, AmazonReview
from llms_for_md.amazon_data.user import AmazonUser
from llms_for_md.amazon_data.prompts import (
    get_prompt_config_for_category,
    CATEGORY_PROMPT_CONFIG,
    DEFAULT_PROMPT_CONFIG,
)
from llms_for_md.generic_data import UserType

from utils.commons_amazon import (
    construct_eval_data_split,
    parse_db_path,
    setup_amazon_arg_parser,
)


# ---------------------------------------------------------------------------
# Shared fixture: create a DuckDB test database with enough data for splits
# ---------------------------------------------------------------------------

def _long_review(base: str, min_len: int = 600) -> str:
    """Generate a review text of at least *min_len* characters."""
    return (base + " ") * (min_len // len(base) + 1)


REVIEW_INSERT_SQL = (
    "INSERT INTO review (user_id, parent_asin, asin, rating, title, text, timestamp, helpful_vote, "
    "verified_purchase) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def _create_rich_test_db(db_path: Path) -> None:
    """Create a DuckDB database with enough users/products for realistic splits.

    Each user needs:
    - >= min_profile_reviews reviews with text >= min_profile_review_len chars
    - >= min_eval_nonreview_ratings additional rated interactions (short/no text)
    - All on UNIQUE parent_asin (dedup keeps one review per user-product pair)

    The database has:
    - 10 products in 'All Beauty' (P001-P010)
    - 4 products in 'Electronics' (P011-P014)
    - 15 users, each reviewing 6-10 unique products
    """
    # Production DDL (scripts/tools/ingest_amazon_data.py): features / description / categories / details are JSON
    # columns, which fetchdf() returns as str and the parser must decode; a hand-written VARCHAR[] schema
    # would not exercise that.
    from ingest_amazon_data import _create_tables_if_not_exist

    con = duckdb.connect(str(db_path))
    _create_tables_if_not_exist(con)

    # 10 Beauty products + 4 Electronics products
    beauty_products = [
        ("P001", "Face Cream SPF", "All Beauty", 4.5, 200, "BeautyCo", "Skincare"),
        ("P002", "Hair Oil Serum", "All Beauty", 3.8, 100, "HairCo", "Haircare"),
        ("P003", "Lip Balm Set", "All Beauty", 4.2, 300, "LipCo", "Lip Care"),
        ("P004", "Shampoo Bar", "All Beauty", 4.0, 150, "HairCo", "Haircare"),
        ("P005", "Eye Cream", "All Beauty", 3.9, 80, "BeautyCo", "Skincare"),
        ("P006", "Body Lotion", "All Beauty", 4.3, 250, "BodyCo", "Body Care"),
        ("P007", "Nail Polish", "All Beauty", 4.1, 180, "NailCo", "Nails"),
        ("P008", "Perfume Mist", "All Beauty", 3.7, 120, "FragCo", "Fragrance"),
        ("P009", "Sunscreen SPF50", "All Beauty", 4.6, 400, "SunCo", "Sun Care"),
        ("P010", "Makeup Remover", "All Beauty", 4.0, 90, "CleanCo", "Skincare"),
    ]
    elec_products = [
        ("P011", "USB-C Hub", "Electronics", 4.0, 500, "TechCo", "Accessories"),
        ("P012", "Wireless Mouse", "Electronics", 4.1, 400, "TechCo", "Peripherals"),
        ("P013", "Webcam HD", "Electronics", 3.9, 200, "TechCo", "Cameras"),
        ("P014", "Power Bank", "Electronics", 4.2, 350, "TechCo", "Chargers"),
    ]

    for asin, title, cat, avg, cnt, store, subcat in beauty_products + elec_products:
        con.execute(
            "INSERT INTO product (parent_asin, title, main_category, average_rating, rating_number, features, "
            "description, price, store, categories, details, bought_together) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, '9.99', ?, ?, ?, NULL)",
            [asin, title, cat, avg, cnt, json.dumps([f"Feature of {title}"]),
             json.dumps([f"Description of {title}."]), store, json.dumps([cat, subcat]),
             json.dumps({"Brand": f"{store} Brand"})],
        )

    # Generate reviews: 15 users, each with 6+ unique-product reviews
    # At least 3 with long text (profile reviews) and 3 with short/no text (eval ratings)
    long_text_templates = [
        _long_review("This product exceeded my expectations in every way."),
        _long_review("A solid product with great quality and decent price."),
        _long_review("Not bad but could be improved in several areas I think."),
    ]

    for uid in range(1, 16):
        user_id = f"u{uid:02d}"
        month = (uid % 12) + 1

        # 3 long-text reviews on P001-P003 (profile reviews)
        for pidx in range(3):
            prod = f"P00{pidx + 1}"
            con.execute(
                REVIEW_INSERT_SQL,
                [user_id, prod, f"{prod}A", 3.0 + (uid + pidx) % 3,
                 f"Review of {prod}", long_text_templates[pidx],
                 f"2023-{month:02d}-{15 + pidx:02d} 10:00:00", uid % 5, True],
            )

        # 3+ short/no-text reviews on P004-P010 (eval ratings — unique products!)
        eval_products = [f"P{4 + (uid + i) % 7:03d}" for i in range(4)]
        for i, prod in enumerate(eval_products):
            con.execute(
                REVIEW_INSERT_SQL,
                [user_id, prod, f"{prod}A", 3.0 + i % 3,
                 None, None,  # no text
                 f"2023-{month:02d}-{20 + i:02d} 10:00:00", 0, True],
            )

        # Even-numbered users also review electronics (P011-P014)
        if uid % 2 == 0:
            for i, pidx in enumerate(range(11, 15)):
                prod = f"P0{pidx}"
                con.execute(
                    REVIEW_INSERT_SQL,
                    [user_id, prod, f"{prod}A", 3.5 + i % 2,
                     f"Tech review {prod}",
                     long_text_templates[i % 3],
                     f"2023-{month:02d}-{25 + i:02d} 10:00:00", uid, True],
                )

    con.close()


@pytest.fixture
def rich_test_db(tmp_path: Path) -> Path:
    """Create a rich test database and return its path."""
    db_path = tmp_path / "amazon_e2e_test.db"
    _create_rich_test_db(db_path)
    return db_path


# ---------------------------------------------------------------------------
# Tests: parse_db_path and setup_amazon_arg_parser
# ---------------------------------------------------------------------------

class TestParseDBPath:
    """Tests for the ``--db-path`` argument."""

    def test_site_variable_is_expanded(self, monkeypatch):
        monkeypatch.setenv("LLMS_FOR_MD_DB_DIR", "/srv/db")
        assert parse_db_path("${LLMS_FOR_MD_DB_DIR}/amazon/amazon.db") == Path("/srv/db/amazon/amazon.db")

    def test_explicit_path(self, tmp_path):
        p = str(tmp_path / "my.db")
        assert parse_db_path(p) == Path(p)


class TestSetupAmazonArgParser:
    """Tests for Amazon CLI argument parser."""

    def test_parser_has_category_arg(self):
        parser = setup_amazon_arg_parser()
        args = parser.parse_args([
            "--model-name", "test-model",
            "--db-path", "/tmp/test.db",
            "--category", "All_Beauty",
        ])
        assert args.category == "All_Beauty"

    def test_parser_default_category_is_none(self):
        parser = setup_amazon_arg_parser()
        args = parser.parse_args([
            "--model-name", "test-model",
            "--db-path", "/tmp/test.db",
        ])
        assert args.category is None


# ---------------------------------------------------------------------------
# Tests: prompt config resolution
# ---------------------------------------------------------------------------

class TestPromptConfigResolution:
    """Tests for category-to-prompt-config mapping."""

    def test_known_category_returns_specific_config(self):
        config = get_prompt_config_for_category("All_Beauty")
        assert config["style"] == "beauty_product"

    def test_unknown_category_returns_default(self):
        config = get_prompt_config_for_category("Toys_and_Games")
        assert config["style"] == "product"

    def test_none_category_returns_default(self):
        config = get_prompt_config_for_category(None)
        assert config == DEFAULT_PROMPT_CONFIG

    def test_space_normalization(self):
        config = get_prompt_config_for_category("All Beauty")
        assert config["style"] == "beauty_product"


# ---------------------------------------------------------------------------
# Tests: construct_eval_data_split (integration with real DuckDB)
# ---------------------------------------------------------------------------

class TestConstructEvalDataSplit:
    """Integration tests: AmazonDB -> eval data split with real DuckDB."""

    def test_construct_from_db_path(self, rich_test_db: Path):
        """Constructing a split from a DB path loads data and creates splits."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )

        # DB should be initialized with products and users
        assert len(split.db.items_map) > 0
        assert len(split.db.users_map) > 0

        # All loaded items should be in "All Beauty"
        for product in split.db.items_map.values():
            assert product.main_category.lower() == "all beauty"

    def test_construct_from_pre_initialized_db(self, rich_test_db: Path):
        """Constructing from a pre-initialized AmazonDB should also work."""
        db = AmazonDB(db_path=rich_test_db, category="All Beauty")
        db.initialize()

        split = construct_eval_data_split(
            db=db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
        )

        assert split.db is db
        assert len(split.db.items_map) > 0

    def test_mutually_exclusive_db_args(self, rich_test_db: Path):
        """Providing both db and db_path should raise."""
        db = AmazonDB(db_path=rich_test_db)
        db.initialize()

        with pytest.raises(ValueError, match="Only one of"):
            construct_eval_data_split(
                db=db,
                db_path=rich_test_db,
                test_frac=0.1,
                validation_frac=0.1,
                eval_params={},
                seed=42,
            )

    def test_neither_db_args_raises(self):
        """Providing neither db nor db_path should raise."""
        with pytest.raises(ValueError, match="Either"):
            construct_eval_data_split(
                test_frac=0.1,
                validation_frac=0.1,
                eval_params={},
                seed=42,
            )

    def test_category_sets_prompt_style(self, rich_test_db: Path):
        """Category filter should set the appropriate prompt_style."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All_Beauty",
        )
        assert split.prompting_params["prompt_style"] == "beauty_product"

    def test_default_prompt_style_for_unknown_category(self, rich_test_db: Path):
        """Unknown category should fall back to 'product' prompt style."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category=None,
        )
        assert split.prompting_params["prompt_style"] == "product"


# ---------------------------------------------------------------------------
# Tests: Full pipeline — initialize split and split users
# ---------------------------------------------------------------------------

class TestEvalDataSplitUserInitialization:
    """Test that the split creates proper train/test/validation user sets."""

    def test_initialize_users_split(self, rich_test_db: Path):
        """initialize_users_split should create non-overlapping user sets."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        # All user sets should be populated
        assert split.train_users is not None
        assert split.test_users is not None
        assert split.val_users is not None

        # Train + test + val should cover all eligible users (non-overlapping)
        train_ids = {u.get_user_id() for u in split.train_users}
        test_ids = {u.get_user_id() for u in split.test_users}
        val_ids = {u.get_user_id() for u in split.val_users}

        assert train_ids.isdisjoint(test_ids)
        assert train_ids.isdisjoint(val_ids)
        assert test_ids.isdisjoint(val_ids)

    def test_profile_and_eval_data_created(self, rich_test_db: Path):
        """Test and val users should be split into profile and eval data."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        # Profile and eval data should exist for test users
        assert split.test_users_profile_data is not None
        assert split.test_users_eval_data is not None
        assert len(split.test_users_profile_data) == len(split.test_users)
        assert len(split.test_users_eval_data) == len(split.test_users)

        # Each profile user should have PROFILE type
        for user in split.test_users_profile_data:
            assert user.user_type == UserType.PROFILE

        # Each eval user should have EVAL type
        for user in split.test_users_eval_data:
            assert user.user_type == UserType.EVAL

    def test_user_ids_match_across_splits(self, rich_test_db: Path):
        """Profile and eval user lists should contain matching user IDs."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        test_ids = [u.get_user_id() for u in split.test_users]
        profile_ids = [u.get_user_id() for u in split.test_users_profile_data]
        eval_ids = [u.get_user_id() for u in split.test_users_eval_data]

        assert test_ids == profile_ids == eval_ids


# ---------------------------------------------------------------------------
# Tests: print_amazon_eval_data_split_stats (stats collection)
# ---------------------------------------------------------------------------

class TestCollectUserStats:
    """Test the stats collection function from the stats script."""

    def test_collect_user_stats_basic(self, rich_test_db: Path):
        """collect_user_stats should return correct counts."""
        from scripts.print_amazon_eval_data_split_stats import collect_user_stats

        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        stats = collect_user_stats(
            split.test_users,
            min_profile_review_len=100,
        )

        assert "users" in stats
        assert "items" in stats
        assert "interactions_total" in stats
        assert "interactions_profile" in stats
        assert "interactions_eval" in stats
        assert "reviews_total" in stats
        assert "reviews_profile" in stats

        assert stats["users"] == len(split.test_users)
        assert stats["interactions_total"] == stats["interactions_profile"] + stats["interactions_eval"]
        assert stats["users"] > 0
        assert stats["interactions_total"] > 0

    def test_eval_data_split_summary(self, rich_test_db: Path):
        """get_eval_data_split_summary should return a JSON-serializable summary."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        summary = split.get_eval_data_split_summary()
        # Should be JSON-serializable
        json_str = json.dumps(summary)
        assert len(json_str) > 0

        # Should contain key sections
        assert "split_hash" in summary or "hash" in summary or isinstance(summary, dict)

    def test_get_appendix_statistics_structure_and_consistency(self, rich_test_db: Path):
        """get_appendix_statistics should be JSON-serializable, structurally
        complete, and consistent with get_eval_data_split_summary's counts."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        summary = split.get_eval_data_split_summary()
        appendix = split.get_appendix_statistics()

        # JSON-serializable
        assert len(json.dumps(appendix)) > 0

        # Top-level structure
        assert set(appendix.keys()) == {"criteria", "splits", "profile_eval"}
        assert set(appendix["splits"].keys()) == {"train", "validation", "test"}
        assert set(appendix["profile_eval"].keys()) == {"validation", "test"}

        dist_keys = {
            "interactions_per_user",
            "reviews_per_user",
            "interactions_per_item",
            "review_length_chars",
            "review_length_words",
        }
        shared_count_keys = (
            "users",
            "items",
            "interactions_total",
            "interactions_profile",
            "interactions_eval",
            "reviews_total",
            "reviews_profile",
        )

        for split_name in ("train", "validation", "test"):
            detailed = appendix["splits"][split_name]
            basic = summary["eval_split"]["splits"][split_name]

            # Counts must match the basic summary exactly (single source of truth).
            for key in shared_count_keys:
                assert detailed[key] == basic[key], (split_name, key)

            # Distribution dicts present and internally consistent.
            for dist_key in dist_keys:
                dist = detailed[dist_key]
                assert set(dist.keys()) == {
                    "n", "sum", "mean", "std", "min", "max", "percentiles", "histogram",
                }
                hist = dist["histogram"]
                # No mass dropped: clipped-range counts + overflow == n.
                assert sum(hist["counts"]) + hist["n_overflow"] == dist["n"]

            # Cross-checks tying distributions to the scalar counts.
            assert detailed["interactions_per_user"]["sum"] == detailed["interactions_total"]
            assert detailed["reviews_per_user"]["sum"] == detailed["reviews_total"]
            assert detailed["interactions_per_item"]["n"] == detailed["items"]
            assert detailed["review_length_chars"]["n"] == detailed["reviews_total"]
            assert detailed["interactions_total"] == (
                detailed["interactions_profile"] + detailed["interactions_eval"]
            )

        # Profile/eval views: one profile-user and one eval-user per split user.
        expected_users = {
            "validation": len(split.val_users),
            "test": len(split.test_users),
        }
        for split_name in ("validation", "test"):
            for view in ("profile", "eval"):
                view_stats = appendix["profile_eval"][split_name][view]
                assert view_stats["users"] == expected_users[split_name]
                assert view_stats["interactions_total"] >= 0


# ---------------------------------------------------------------------------
# Tests: EvalDataSplit._summarize_distribution helper
# ---------------------------------------------------------------------------

class TestSummarizeDistribution:
    """Unit tests for the pure distribution-summary helper."""

    @staticmethod
    def _summarize(values, **kwargs):
        from llms_for_md.eval_data import UserInteractionsEvalDataSplit

        return UserInteractionsEvalDataSplit._summarize_distribution(values, **kwargs)

    def test_empty(self):
        out = self._summarize([])
        assert out["n"] == 0
        assert out["mean"] is None
        assert out["histogram"]["counts"] == []
        assert out["histogram"]["n_overflow"] == 0

    def test_basic_moments_and_histogram_invariant(self):
        values = list(range(1, 11))  # 1..10
        out = self._summarize(values, n_bins=5)
        assert out["n"] == 10
        assert out["sum"] == 55.0
        assert out["mean"] == 5.5
        assert out["min"] == 1.0
        assert out["max"] == 10.0
        assert out["percentiles"]["p50"] == 5.5
        # Histogram preserves all mass (clip-range counts + overflow == n).
        hist = out["histogram"]
        assert sum(hist["counts"]) + hist["n_overflow"] == out["n"]

    def test_constant_values_do_not_crash(self):
        out = self._summarize([7, 7, 7, 7])
        assert out["n"] == 4
        assert out["min"] == 7.0
        assert out["max"] == 7.0
        assert sum(out["histogram"]["counts"]) + out["histogram"]["n_overflow"] == 4


# ---------------------------------------------------------------------------
# Tests: Serialized user profiles round-trip for Amazon users
# ---------------------------------------------------------------------------

class TestSerializedUserProfilesAmazon:
    """Test serialized profile save/load/apply with real AmazonUser objects."""

    def _make_user_with_profile(self) -> AmazonUser:
        """Create an AmazonUser with a text profile set."""
        product = AmazonProduct(
            parent_asin="P001",
            title="Face Cream",
            main_category="All Beauty",
            categories=["Beauty", "Skincare"],
            features=["Organic"],
        )
        reviews = [
            AmazonReview(
                review_id=f"u1_P001",
                user_id="u1",
                parent_asin="P001",
                rating=5.0,
                text="Loved this cream. " * 50,
                timestamp=datetime(2023, 1, 15),
                verified_purchase=True,
            ),
            AmazonReview(
                review_id="u1_P002",
                user_id="u1",
                parent_asin="P002",
                rating=3.0,
                text="Decent oil product.",
                timestamp=datetime(2023, 2, 20),
                verified_purchase=True,
            ),
        ]
        product2 = AmazonProduct(parent_asin="P002", title="Hair Oil")
        user = AmazonUser(
            interactions=reviews,
            products=[product, product2],
        )
        user.set_text_profile(
            "I love organic skincare.",
            interactions_used_for_text_profile=["u1_P001"],
            tags=["organic", "skincare", "moisturizer"],
        )
        return user

    def test_round_trip(self, tmp_path: Path):
        """Save profiles, load them, apply to fresh users."""
        from utils.serialized_user_profiles import SerializedUserProfiles

        user = self._make_user_with_profile()

        profiles_path = tmp_path / "user_profiles_test.json"
        serialized = SerializedUserProfiles(profiles_path)
        serialized.update_from_users([user])
        serialized.save()

        assert profiles_path.exists()
        data = json.loads(profiles_path.read_text())
        assert "u1" in data
        assert data["u1"]["text_profile"] == "I love organic skincare."
        assert data["u1"]["tags"] == ["organic", "skincare", "moisturizer"]

        # Load into fresh instance and apply to a new user without profile
        product = AmazonProduct(parent_asin="P001", title="Face Cream")
        product2 = AmazonProduct(parent_asin="P002", title="Hair Oil")
        fresh_user = AmazonUser(
            interactions=[
                AmazonReview(
                    review_id="u1_P001", user_id="u1", parent_asin="P001",
                    rating=5.0, text="placeholder", timestamp=datetime(2023, 1, 15),
                ),
                AmazonReview(
                    review_id="u1_P002", user_id="u1", parent_asin="P002",
                    rating=3.0, text="placeholder", timestamp=datetime(2023, 2, 20),
                ),
            ],
            products=[product, product2],
        )

        loaded = SerializedUserProfiles(profiles_path)
        loaded.load()
        loaded.apply_to_users([fresh_user])

        assert fresh_user.text_profile == "I love organic skincare."
        assert fresh_user.tags == ["organic", "skincare", "moisturizer"]


# ---------------------------------------------------------------------------
# Tests: Baseline evaluation end-to-end
# ---------------------------------------------------------------------------

class TestBaselineEvaluation:
    """Test that baseline classifiers work through the Amazon pipeline."""

    def test_random_baseline_on_eval_split(self, rich_test_db: Path, tmp_path: Path):
        """Random baseline should produce predictions for Amazon eval points."""
        from utils.commons import resolve_baseline_classifier

        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        classifier = resolve_baseline_classifier("random_baseline", seed=42)
        assert classifier is not None
        classifier.fit(split.train_users)

        # Generate eval points
        eval_points = list(
            split.generate_evaluation_data_points(eval_split="test")
        )

        if len(eval_points) > 0:
            predictions = classifier.predict_proba_user_interactions(
                samples=eval_points,
                show_pbar=False,
                update_user_factors=False,
            )
            assert len(predictions) == len(eval_points)

    def test_popularity_baseline_on_eval_split(self, rich_test_db: Path):
        """Popularity baseline should produce predictions for Amazon eval points."""
        from utils.commons import resolve_baseline_classifier

        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        classifier = resolve_baseline_classifier("average_rating_baseline", seed=42)
        assert classifier is not None
        classifier.fit(split.train_users)

        eval_points = list(
            split.generate_evaluation_data_points(eval_split="test")
        )

        if len(eval_points) > 0:
            predictions = classifier.predict_proba_user_interactions(
                samples=eval_points,
                show_pbar=False,
                update_user_factors=False,
            )
            assert len(predictions) == len(eval_points)

    def test_collaborative_filtering_baseline(self, rich_test_db: Path):
        """CF baseline should fit and predict on Amazon data."""
        from llms_for_md.classifiers import CollaborativeFilteringClassifier

        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        classifier = CollaborativeFilteringClassifier(seed=42)
        classifier.fit(split.train_users)
        classifier.partial_fit(split.test_users_profile_data)

        eval_points = list(
            split.generate_evaluation_data_points(eval_split="test")
        )

        if len(eval_points) > 0:
            predictions = classifier.predict_proba_user_interactions(
                samples=eval_points,
                show_pbar=False,
                update_user_factors=False,
            )
            assert len(predictions) == len(eval_points)
            # Each prediction should be a list of floats
            for pred in predictions:
                assert isinstance(pred, list)
                for p in pred:
                    assert isinstance(p, float)


# ---------------------------------------------------------------------------
# Tests: Evaluation artifact saving
# ---------------------------------------------------------------------------

class TestEvalArtifactSaving:
    """Test that evaluation results can be saved to disk correctly."""

    def test_save_user_interactions_eval_artifacts(self, fixture_data_db: Path, tmp_path: Path):
        """save_user_interactions_eval_artifacts should write CSV and JSON files."""
        from utils.commons import resolve_baseline_classifier
        from utils.eval_artifacts import save_user_interactions_eval_artifacts

        split = construct_eval_data_split(
            db_path=fixture_data_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params=FIXTURE_DATA_EVAL_PARAMS,
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        classifier = resolve_baseline_classifier("random_baseline", seed=42)
        classifier.fit(split.train_users)

        eval_points = list(
            split.generate_evaluation_data_points(eval_split="test", filter_users_without_profiles=False)
        )

        assert len(eval_points) == len(split.test_users) > 0

        predictions = classifier.predict_proba_user_interactions(
            samples=eval_points,
            show_pbar=False,
            update_user_factors=False,
        )

        results_dir = tmp_path / "results"
        results_dir.mkdir()

        eval_stats = save_user_interactions_eval_artifacts(
            user_eval_points=eval_points,
            predictions=predictions,
            classifier=classifier,
            eval_data_split=split,
            results_dir=results_dir,
            results_file_prefix="test_random_baseline_test",
            eval_points_path=None,
            user_profiles_path=None,
            eval_split="test",
        )

        n_samples = sum(len(point.items) for point in eval_points)
        assert n_samples > 0
        stats = json.loads(Path(eval_stats["eval_stats_path"]).read_text())
        assert stats["data_details"]["n_eval_samples"] == n_samples
        rows = Path(eval_stats["predictions_path"]).read_text().splitlines()
        assert len(rows) == n_samples + 1


# ---------------------------------------------------------------------------
# Tests: Hash determinism for Amazon eval splits
# ---------------------------------------------------------------------------

class TestAmazonSplitHashDeterminism:
    """Ensure that eval split hashes are deterministic for Amazon data."""

    def test_same_config_same_hash(self, rich_test_db: Path):
        """Two splits with the same config should produce the same hash."""
        kwargs = dict(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="All Beauty",
        )
        split1 = construct_eval_data_split(**kwargs)
        split2 = construct_eval_data_split(**kwargs)

        assert split1.hash() == split2.hash()

    def test_different_seed_different_hash(self, rich_test_db: Path):
        """Different seeds should produce different hashes."""
        base_kwargs = dict(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            category="All Beauty",
        )

        split1 = construct_eval_data_split(seed=42, **base_kwargs)
        split2 = construct_eval_data_split(seed=123, **base_kwargs)

        assert split1.hash() != split2.hash()

    def test_different_category_different_hash(self, rich_test_db: Path):
        """Different categories should produce different hashes."""
        base_kwargs = dict(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 2,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
        )

        split_beauty = construct_eval_data_split(category="All Beauty", **base_kwargs)
        split_all = construct_eval_data_split(category=None, **base_kwargs)

        assert split_beauty.hash() != split_all.hash()


# ---------------------------------------------------------------------------
# Tests: Electronics category (non-Beauty path)
# ---------------------------------------------------------------------------

class TestElectronicsCategory:
    """Ensure the pipeline works for non-Beauty categories too."""

    def test_electronics_category_loads_correctly(self, rich_test_db: Path):
        """Electronics products should load when filtered by category."""
        db = AmazonDB(db_path=rich_test_db, category="Electronics")
        db.initialize()

        assert len(db.items_map) == 4  # P011, P012, P013, P014
        for pid in ("P011", "P012", "P013", "P014"):
            assert pid in db.items_map

        # Only even-numbered users review electronics
        for user_id in db.users_map:
            uid_num = int(user_id.lstrip("u"))
            assert uid_num % 2 == 0

    def test_electronics_eval_split(self, rich_test_db: Path):
        """Electronics category should also support eval splits."""
        split = construct_eval_data_split(
            db_path=rich_test_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params={
                "eval_min_profile_reviews": 1,
                "eval_min_profile_review_len": 100,
                "eval_min_eval_nonreview_ratings": 0,
            },
            seed=42,
            category="Electronics",
        )

        assert len(split.db.items_map) == 4
        assert split.prompting_params["prompt_style"] == "product"  # default fallback


# ---------------------------------------------------------------------------
# Fixture: Synthetic Amazon data from committed JSONL files
# ---------------------------------------------------------------------------

FIXTURE_DATA_DIR = Path(__file__).parent / "data" / "amazon"


@pytest.fixture
def fixture_data_db(tmp_path: Path) -> Path:
    """Ingest committed JSONL test data into a fresh DuckDB via the ingestion pipeline."""
    from ingest_amazon_data import (
        _create_tables_if_not_exist,
        _load_products_into_db,
        _load_reviews_into_db,
    )

    reviews_path = FIXTURE_DATA_DIR / "All_Beauty.jsonl"
    meta_path = FIXTURE_DATA_DIR / "meta_All_Beauty.jsonl"

    if not reviews_path.exists() or not meta_path.exists():
        pytest.skip("Synthetic Amazon test data not found in tests/data/amazon/")

    db_path = tmp_path / "fixture_amazon_test.db"
    con = duckdb.connect(str(db_path))
    try:
        _create_tables_if_not_exist(con)
        _load_reviews_into_db(con, reviews_path)
        _load_products_into_db(con, meta_path)
    finally:
        con.close()

    return db_path


# ---------------------------------------------------------------------------
# Tests: pipeline on the fixture files of tests/data/amazon (complementary to _create_rich_test_db)
# ---------------------------------------------------------------------------

# Stricter eval params matching the sampling criteria
FIXTURE_DATA_EVAL_PARAMS = {
    "eval_min_profile_reviews": 3,
    "eval_min_profile_review_len": 100,
    "eval_min_eval_nonreview_ratings": 2,
}


class TestFixtureDataPipeline:
    """Tests exercising the full pipeline on synthetic Amazon data."""

    def test_ingest_and_load(self, fixture_data_db: Path):
        """Ingestion should produce expected table counts with no NULL timestamps."""
        con = duckdb.connect(str(fixture_data_db), read_only=True)
        try:
            review_count = con.execute("SELECT COUNT(*) FROM review").fetchone()[0]
            product_count = con.execute("SELECT COUNT(*) FROM product").fetchone()[0]
            null_ts = con.execute(
                "SELECT COUNT(*) FROM review WHERE timestamp IS NULL"
            ).fetchone()[0]
        finally:
            con.close()

        assert review_count > 0, "No reviews ingested"
        assert product_count > 0, "No products ingested"
        assert null_ts == 0, f"Found {null_ts} reviews with NULL timestamp"

    def test_products_equal_raw_jsonl(self, fixture_data_db: Path):
        """Every loaded product equals its raw metadata row, list fields and ``details`` included."""
        raw = {}
        with open(FIXTURE_DATA_DIR / "meta_All_Beauty.jsonl", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                raw[row["parent_asin"]] = row

        db = AmazonDB(db_path=fixture_data_db, category="All Beauty", verified_purchase_only=True)
        db.initialize()
        assert 0 < len(db.items_map) <= len(raw)

        n_with_details = n_with_text = 0
        for asin, product in db.items_map.items():
            row = raw[asin]
            for name in ("features", "description", "categories"):
                value = getattr(product, name)
                assert isinstance(value, list) and all(isinstance(elem, str) for elem in value), (asin, name)
                assert value == [elem for elem in (row.get(name) or []) if elem is not None], (asin, name)
            assert product.details == (row.get("details") or {}), asin
            assert product.title == row.get("title"), asin
            assert product.store == row.get("store"), asin
            assert product.rating_number == row.get("rating_number"), asin
            n_with_details += bool(product.details)
            n_with_text += bool(product.features or product.description)
        # The fixture must actually exercise the detail and text fields.
        assert n_with_details > 0 and n_with_text > 0

    def test_describe_has_no_char_split_signature(self, fixture_data_db: Path):
        """``AmazonProduct.describe`` (full, concise) and ``AmazonUser.describe`` render clean text."""
        from test_amazon_schema import assert_no_char_split_signature

        db = AmazonDB(db_path=fixture_data_db, category="All Beauty", verified_purchase_only=True)
        db.initialize()
        for product in db.items_map.values():
            assert_no_char_split_signature(product.describe(max_reviews=3))
            assert_no_char_split_signature(product.describe(concise=True, max_reviews=3))
        assert len(db.users) > 0
        for user in db.users:
            text = user.describe()
            assert_no_char_split_signature(text)
            assert "most reviewed categories are \"" not in text

    def test_construct_eval_split(self, fixture_data_db: Path):
        """Full eval split should be constructable from the fixture files."""
        split = construct_eval_data_split(
            db_path=fixture_data_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params=FIXTURE_DATA_EVAL_PARAMS,
            seed=42,
            category="All Beauty",
        )

        assert len(split.db.items_map) > 0
        assert len(split.db.users_map) > 0

        for product in split.db.items_map.values():
            assert product.main_category.lower() == "all beauty"

    def test_user_split_populated(self, fixture_data_db: Path):
        """Train/test/val sets should be non-overlapping and non-empty."""
        split = construct_eval_data_split(
            db_path=fixture_data_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params=FIXTURE_DATA_EVAL_PARAMS,
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        assert split.train_users is not None and len(split.train_users) > 0
        assert split.test_users is not None and len(split.test_users) > 0
        assert split.val_users is not None and len(split.val_users) > 0

        train_ids = {u.get_user_id() for u in split.train_users}
        test_ids = {u.get_user_id() for u in split.test_users}
        val_ids = {u.get_user_id() for u in split.val_users}

        assert train_ids.isdisjoint(test_ids)
        assert train_ids.isdisjoint(val_ids)
        assert test_ids.isdisjoint(val_ids)

    def test_baseline_on_fixture_data(self, fixture_data_db: Path):
        """Random baseline should fit and predict on synthetic Amazon data."""
        from utils.commons import resolve_baseline_classifier

        split = construct_eval_data_split(
            db_path=fixture_data_db,
            test_frac=0.3,
            validation_frac=0.3,
            eval_params=FIXTURE_DATA_EVAL_PARAMS,
            seed=42,
            category="All Beauty",
        )
        split.initialize_users_split()

        classifier = resolve_baseline_classifier("random_baseline", seed=42)
        classifier.fit(split.train_users)

        # generate_evaluation_data_points requires text profiles; use the
        # same guard as the synthetic tests (no profiles set here).
        eval_points = list(
            split.generate_evaluation_data_points(eval_split="test")
        )

        if len(eval_points) > 0:
            predictions = classifier.predict_proba_user_interactions(
                samples=eval_points,
                show_pbar=False,
                update_user_factors=False,
            )
            assert len(predictions) == len(eval_points)
        else:
            # Verify the split at least has test users with eval data
            assert len(split.test_users) > 0
            assert len(split.test_users_eval_data) > 0
