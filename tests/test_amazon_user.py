"""Tests for llms_for_md.amazon_data.user (AmazonUser)."""

from datetime import datetime

import pytest

from llms_for_md.amazon_data.schema import AmazonProduct, AmazonReview
from llms_for_md.amazon_data.user import AmazonUser
from llms_for_md.generic_data import UserType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def product_cream() -> AmazonProduct:
    return AmazonProduct(
        parent_asin="B001",
        title="Face Cream",
        main_category="All Beauty",
        average_rating=4.5,
        categories=["Beauty", "Skincare"],
        features=["Organic"],
        price=19.99,
        store="BeautyCo",
    )


@pytest.fixture
def product_oil() -> AmazonProduct:
    return AmazonProduct(
        parent_asin="B002",
        title="Hair Oil",
        main_category="All Beauty",
        categories=["Beauty", "Haircare"],
        features=["Natural oils"],
        price=12.99,
        store="HairCare",
    )


@pytest.fixture
def product_shampoo() -> AmazonProduct:
    return AmazonProduct(
        parent_asin="B003",
        title="Shampoo",
        main_category="All Beauty",
        categories=["Beauty", "Haircare"],
        features=["Sulfate-free"],
        price=8.99,
    )


@pytest.fixture
def review_1() -> AmazonReview:
    return AmazonReview(
        review_id="u1_B001",
        user_id="u1",
        parent_asin="B001",
        rating=5.0,
        title="Love it",
        text="This face cream is truly wonderful. I use it every day and it has transformed my skin.",
        timestamp=datetime(2023, 1, 15),
        helpful_vote=3,
        verified_purchase=True,
    )


@pytest.fixture
def review_2() -> AmazonReview:
    return AmazonReview(
        review_id="u1_B002",
        user_id="u1",
        parent_asin="B002",
        rating=3.0,
        title="Okay",
        text="The hair oil is decent but nothing special.",
        timestamp=datetime(2023, 3, 20),
        helpful_vote=1,
        verified_purchase=True,
    )


@pytest.fixture
def review_3() -> AmazonReview:
    return AmazonReview(
        review_id="u1_B003",
        user_id="u1",
        parent_asin="B003",
        rating=4.0,
        text="Good shampoo, leaves hair soft.",
        timestamp=datetime(2023, 6, 10),
        helpful_vote=0,
        verified_purchase=True,
    )


@pytest.fixture
def sample_user(
    product_cream, product_oil, product_shampoo,
    review_1, review_2, review_3,
) -> AmazonUser:
    return AmazonUser(
        interactions=[review_1, review_2, review_3],
        products=[product_cream, product_oil, product_shampoo],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAmazonUserInit:
    """Tests for AmazonUser construction and validation."""

    def test_basic_construction(self, sample_user: AmazonUser):
        assert sample_user.get_user_id() == "u1"
        assert sample_user.user_id == "u1"
        assert len(sample_user.get_interactions_sorted()) == 3
        assert len(sample_user.get_items()) == 3
        assert sample_user.user_type == UserType.FULL

    def test_empty_interactions_raises(self, product_cream: AmazonProduct):
        with pytest.raises(ValueError, match="at least one interaction"):
            AmazonUser(interactions=[], products=[product_cream])

    def test_empty_products_raises(self, review_1: AmazonReview):
        with pytest.raises(ValueError, match="at least one interaction"):
            AmazonUser(interactions=[review_1], products=[])

    def test_mixed_user_ids_raises(self, product_cream: AmazonProduct):
        r1 = AmazonReview(
            review_id="u1_B001", user_id="u1", parent_asin="B001", rating=5.0,
            timestamp=datetime(2023, 1, 1),
        )
        r2 = AmazonReview(
            review_id="u2_B001", user_id="u2", parent_asin="B001", rating=3.0,
            timestamp=datetime(2023, 2, 1),
        )
        with pytest.raises(ValueError, match="Expected 1 user_id"):
            AmazonUser(interactions=[r1, r2], products=[product_cream])

    def test_products_filtered_to_interacted(self):
        """Products not referenced by any interaction should be excluded."""
        product_a = AmazonProduct(parent_asin="A")
        product_b = AmazonProduct(parent_asin="B")
        review = AmazonReview(
            review_id="u1_A", user_id="u1", parent_asin="A",
            rating=4.0, timestamp=datetime(2023, 1, 1),
        )
        user = AmazonUser(interactions=[review], products=[product_a, product_b])
        assert len(user.get_items()) == 1
        assert user.get_items()[0].parent_asin == "A"


class TestAmazonUserInteractions:
    """Tests for interaction-related methods."""

    def test_interactions_sorted_chronologically(self, sample_user: AmazonUser):
        interactions = sample_user.get_interactions_sorted()
        timestamps = [it.timestamp for it in interactions]
        assert timestamps == sorted(timestamps)

    def test_split_interactions_on_date(self, sample_user: AmazonUser):
        cutoff = datetime(2023, 4, 1)
        past, future = sample_user.split_interactions_on_date(cutoff)

        assert len(past) == 2  # Jan 15 and Mar 20
        assert len(future) == 1  # Jun 10
        assert past[0].review_id == "u1_B001"
        assert past[1].review_id == "u1_B002"
        assert future[0].review_id == "u1_B003"

    def test_split_all_past(self, sample_user: AmazonUser):
        cutoff = datetime(2024, 1, 1)
        past, future = sample_user.split_interactions_on_date(cutoff)
        assert len(past) == 3
        assert len(future) == 0

    def test_split_all_future(self, sample_user: AmazonUser):
        cutoff = datetime(2022, 1, 1)
        past, future = sample_user.split_interactions_on_date(cutoff)
        assert len(past) == 0
        assert len(future) == 3


class TestAmazonUserSplit:
    """Tests for split_into_user_profile_and_eval_data."""

    def test_split_profile_eval(self, sample_user: AmazonUser):
        profile, eval_user = sample_user.split_into_user_profile_and_eval_data(
            min_review_length=50,
        )

        # review_1 text is ~83 chars, review_2 ~43 chars, review_3 ~30 chars
        # Only review_1 has text >= 50
        assert profile.user_type == UserType.PROFILE
        assert eval_user.user_type == UserType.EVAL

        profile_ids = {it.review_id for it in profile.get_interactions_sorted()}
        eval_ids = {it.review_id for it in eval_user.get_interactions_sorted()}

        # Profile gets the review with long text, eval gets the rest
        assert "u1_B001" in profile_ids
        assert "u1_B002" in eval_ids
        assert "u1_B003" in eval_ids

        # No overlap
        assert profile_ids.isdisjoint(eval_ids)

    def test_split_with_low_threshold(self, sample_user: AmazonUser):
        """With low threshold, all reviews go to profile -- eval gets empty interactions.

        AmazonUser requires at least one interaction, so constructing an eval
        user with zero interactions raises ValueError.
        """
        with pytest.raises(ValueError, match="at least one interaction"):
            sample_user.split_into_user_profile_and_eval_data(
                min_review_length=1,
            )


class TestAmazonUserLookups:
    """Tests for lookup helper methods."""

    def test_interaction_to_product(self, sample_user: AmazonUser):
        product = sample_user.interaction_to_product("u1_B001")
        assert product.parent_asin == "B001"

    def test_interaction_to_product_not_found(self, sample_user: AmazonUser):
        with pytest.raises(ValueError, match="not found"):
            sample_user.interaction_to_product("nonexistent")

    def test_product_to_interaction(self, sample_user: AmazonUser):
        review = sample_user.product_to_interaction("B002")
        assert review.review_id == "u1_B002"

    def test_product_to_interaction_not_found(self, sample_user: AmazonUser):
        with pytest.raises(ValueError, match="No review found"):
            sample_user.product_to_interaction("NONEXISTENT")


class TestAmazonUserStatistics:
    """Tests for statistics methods."""

    def test_average_rating(self, sample_user: AmazonUser):
        interactions = sample_user.get_interactions_sorted()
        avg = sample_user.compute_average_rating_given_interactions(interactions)
        # (5.0 + 3.0 + 4.0) / 3 = 4.0
        assert abs(avg - 4.0) < 1e-6

    def test_category_stats(self, sample_user: AmazonUser):
        interactions = sample_user.get_interactions_sorted()
        stats = sample_user.compute_category_stats_given_interactions(interactions)

        # B001 categories: Beauty, Skincare -> rating 5.0
        # B002 categories: Beauty, Haircare -> rating 3.0
        # B003 categories: Beauty, Haircare -> rating 4.0
        # Beauty: 3 interactions, avg (5+3+4)/3 = 4.0
        # Haircare: 2 interactions, avg (3+4)/2 = 3.5
        # Skincare: 1 interaction, avg 5.0

        beauty = next(s for s in stats if s["category"] == "Beauty")
        assert beauty["n_interactions"] == 3
        assert abs(beauty["avg_rating"] - 4.0) < 1e-6

        haircare = next(s for s in stats if s["category"] == "Haircare")
        assert haircare["n_interactions"] == 2
        assert abs(haircare["avg_rating"] - 3.5) < 1e-6

        skincare = next(s for s in stats if s["category"] == "Skincare")
        assert skincare["n_interactions"] == 1
        assert abs(skincare["avg_rating"] - 5.0) < 1e-6

        # Sorted by n_interactions descending
        assert stats[0]["category"] == "Beauty"


class TestAmazonUserDescribe:
    """Tests for describe() method."""

    def test_describe_basic(self, sample_user: AmazonUser):
        desc = sample_user.describe(include_user_stats=False)

        assert "User has reviewed 3 products" in desc
        assert "average rating of 4.0" in desc
        # Should contain product names
        assert "Face Cream" in desc
        assert "Hair Oil" in desc
        assert "Shampoo" in desc

    def test_describe_with_stats(self, sample_user: AmazonUser):
        desc = sample_user.describe(include_user_stats=True)
        assert "most reviewed" in desc

    def test_describe_with_cutoff_date(self, sample_user: AmazonUser):
        desc = sample_user.describe(cutoff_date=datetime(2023, 4, 1))
        # Should only include reviews before April 1
        assert "User has reviewed 2 products" in desc
        assert "Face Cream" in desc
        assert "Hair Oil" in desc
        assert "Shampoo" not in desc

    def test_describe_with_interaction_ids(self, sample_user: AmazonUser):
        desc = sample_user.describe(interaction_ids_to_include=["u1_B001"])
        assert "User has reviewed 1 product" in desc
        assert "Face Cream" in desc
        assert "Hair Oil" not in desc

    def test_describe_max_reviews(self, sample_user: AmazonUser):
        desc = sample_user.describe(max_reviews=1, include_user_stats=False)
        # Should only show the most recent 1 review (June 10, Shampoo)
        # The header still mentions all considered interactions
        assert "Shampoo" in desc

    def test_describe_empty_interactions(self):
        """describe() with cutoff that excludes all interactions."""
        product = AmazonProduct(parent_asin="B001", title="Cream")
        review = AmazonReview(
            review_id="u1_B001", user_id="u1", parent_asin="B001",
            rating=5.0, timestamp=datetime(2023, 6, 1),
        )
        user = AmazonUser(interactions=[review], products=[product])
        desc = user.describe(cutoff_date=datetime(2020, 1, 1))
        assert "no interactions" in desc.lower() or "New user" in desc


class TestAmazonUserTextProfile:
    """Tests for text profile management."""

    def test_set_text_profile(self, sample_user: AmazonUser):
        assert sample_user.text_profile is None
        sample_user.set_text_profile(
            "I love organic skincare products.",
            interactions_used_for_text_profile=["u1_B001"],
            tags=["organic", "skincare"],
        )
        assert sample_user.text_profile == "I love organic skincare products."
        assert sample_user.tags == ["organic", "skincare"]
        assert sample_user.interactions_used_for_text_profile == ["u1_B001"]

    def test_init_with_text_profile(
        self, review_1, product_cream,
    ):
        user = AmazonUser(
            interactions=[review_1],
            products=[product_cream],
            text_profile="Pre-set profile",
            tags=["beauty"],
        )
        assert user.text_profile == "Pre-set profile"
        assert user.tags == ["beauty"]


# ---------------------------------------------------------------------------
# Category header from products built the way production builds them
# ---------------------------------------------------------------------------

class TestCategoryStatsFromProductionTypedProducts:
    """DuckDB hands the ``categories`` JSON column over as a string; the user header must count categories, not
    characters (a header such as ``Their most reviewed categories are ",  , i``)."""

    @staticmethod
    def _user() -> AmazonUser:
        from llms_for_md.amazon_data.schema import product_factory

        rows = [
            {"parent_asin": "B001", "title": "Kind of Blue", "main_category": "Digital Music",
             "categories": '["CDs & Vinyl","Jazz"]', "features": "[]", "description": "[]", "details": "{}"},
            {"parent_asin": "B002", "title": "Blue Train", "main_category": "Digital Music",
             "categories": '["CDs & Vinyl","Jazz"]', "features": "[]", "description": "[]", "details": "{}"},
            {"parent_asin": "B003", "title": "Abbey Road", "main_category": "Digital Music",
             "categories": '["CDs & Vinyl","Rock"]', "features": "[]", "description": "[]", "details": "{}"},
        ]
        products = [product_factory(row) for row in rows]
        reviews = [
            AmazonReview(review_id=f"u9_{p.parent_asin}", user_id="u9", parent_asin=p.parent_asin, rating=rating,
                         text="A record I keep coming back to, for many reasons.", timestamp=datetime(2023, 1, day))
            for p, rating, day in zip(products, (5.0, 4.0, 3.0), (1, 2, 3))
        ]
        return AmazonUser(reviews, products)

    def test_category_stats_count_categories(self):
        user = self._user()
        stats = user.compute_category_stats_given_interactions(user.get_interactions_sorted())
        by_category = {s["category"]: s["n_interactions"] for s in stats}
        assert by_category == {"CDs & Vinyl": 3, "Jazz": 2, "Rock": 1}
        assert all(len(category) > 1 for category in by_category)

    def test_describe_header_names_categories(self):
        text = self._user().describe()
        assert "CDs & Vinyl" in text
        assert "Categories: [, " not in text
