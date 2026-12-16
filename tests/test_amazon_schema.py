"""Tests for llms_for_md.amazon_data.schema (AmazonReview, AmazonProduct, factories)."""

from datetime import datetime

import pytest

from llms_for_md.amazon_data.schema import (
    AmazonProduct,
    AmazonReview,
    PARSE_FALLBACK_COUNTS,
    STRICT_PARSE_ENV,
    AmazonMetadataParseError,
    _to_dict,
    _to_list,
    product_factory,
    review_factory,
)


# ---------------------------------------------------------------------------
# AmazonReview
# ---------------------------------------------------------------------------

class TestAmazonReview:
    """Unit tests for the AmazonReview dataclass."""

    @pytest.fixture
    def basic_review(self) -> AmazonReview:
        return AmazonReview(
            review_id="u1_B000001",
            user_id="u1",
            parent_asin="B000001",
            rating=4.0,
            title="Good product",
            text="I really liked this product. It works great and I would buy it again.",
            timestamp=datetime(2023, 6, 15, 12, 0, 0),
            helpful_vote=5,
            verified_purchase=True,
            asin="B000001A",
        )

    def test_construction(self, basic_review: AmazonReview):
        assert basic_review.review_id == "u1_B000001"
        assert basic_review.user_id == "u1"
        assert basic_review.parent_asin == "B000001"
        assert basic_review.rating == 4.0
        assert basic_review.helpful_vote == 5
        assert basic_review.verified_purchase is True

    def test_base_interaction_methods(self, basic_review: AmazonReview):
        assert basic_review.get_interaction_id() == "u1_B000001"
        assert basic_review.get_user_id() == "u1"
        assert basic_review.get_item_id() == "B000001"
        assert basic_review.get_date_updated() == datetime(2023, 6, 15, 12, 0, 0)
        assert basic_review.get_rating_value() == 4.0
        assert basic_review.get_review_text() == basic_review.text

    def test_get_details(self, basic_review: AmazonReview):
        details = basic_review.get_details()
        assert details["review_id"] == "u1_B000001"
        assert details["user_id"] == "u1"
        assert details["parent_asin"] == "B000001"
        assert details["rating"] == 4.0
        assert details["helpful_vote"] == 5
        assert details["verified_purchase"] is True
        assert isinstance(details["text_length"], int)

    def test_delete_review_text(self, basic_review: AmazonReview):
        stripped = basic_review.delete_review_text()
        assert stripped.text is None
        assert stripped.title is None
        # Original is unchanged (frozen)
        assert basic_review.text is not None
        assert basic_review.title is not None
        # Other fields preserved
        assert stripped.review_id == basic_review.review_id
        assert stripped.rating == basic_review.rating

    def test_describe_full(self, basic_review: AmazonReview):
        desc = basic_review.describe()
        assert "Review:" in desc
        assert "Good product" in desc  # title
        assert "Helpful votes: 5" in desc
        assert "Verified purchase" in desc
        assert "User rating: 4 (out of 5)" in desc

    def test_describe_no_text(self):
        review = AmazonReview(
            review_id="u2_B000002",
            user_id="u2",
            parent_asin="B000002",
            rating=3.0,
        )
        desc = review.describe()
        assert "User rating: 3 (out of 5)" in desc
        # No "Review:" line since there's no text
        assert "Review:" not in desc

    def test_describe_title_only(self):
        review = AmazonReview(
            review_id="u2_B000002",
            user_id="u2",
            parent_asin="B000002",
            rating=3.0,
            title="Just okay",
        )
        desc = review.describe()
        assert "Review: [Just okay]" in desc

    def test_describe_truncation(self):
        long_text = "A" * 20_000
        review = AmazonReview(
            review_id="u3_B000003",
            user_id="u3",
            parent_asin="B000003",
            rating=5.0,
            text=long_text,
        )
        desc = review.describe(max_review_length=100)
        # Should be truncated
        assert desc.count("A") < 20_000
        assert "..." in desc

    def test_frozen(self, basic_review: AmazonReview):
        with pytest.raises(AttributeError):
            basic_review.rating = 5.0  # type: ignore[misc]

    def test_defaults(self):
        """Minimal construction with only required fields."""
        review = AmazonReview(
            review_id="u4_B000004",
            user_id="u4",
            parent_asin="B000004",
            rating=2.5,
        )
        assert review.title is None
        assert review.text is None
        assert review.timestamp is None
        assert review.helpful_vote == 0
        assert review.verified_purchase is False
        assert review.asin is None


# ---------------------------------------------------------------------------
# AmazonProduct
# ---------------------------------------------------------------------------

class TestAmazonProduct:
    """Unit tests for the AmazonProduct dataclass."""

    @pytest.fixture
    def basic_product(self) -> AmazonProduct:
        return AmazonProduct(
            parent_asin="B000001",
            title="Organic Face Cream",
            main_category="All Beauty",
            average_rating=4.3,
            rating_number=150,
            features=["Organic ingredients", "Fragrance-free", "SPF 30"],
            description=["A gentle face cream for all skin types."],
            price="24.99",
            store="NaturalBeauty",
            categories=["Beauty", "Skincare", "Face Moisturizers"],
            details={"Brand": "NaturalBeauty", "Weight": "2 oz"},
        )

    def test_construction(self, basic_product: AmazonProduct):
        assert basic_product.parent_asin == "B000001"
        assert basic_product.title == "Organic Face Cream"
        assert basic_product.main_category == "All Beauty"
        assert basic_product.average_rating == 4.3
        assert basic_product.rating_number == 150
        assert len(basic_product.features) == 3
        assert basic_product.price == "24.99"
        assert basic_product.store == "NaturalBeauty"
        assert basic_product.reviews == []  # default empty

    def test_base_item_methods(self, basic_product: AmazonProduct):
        assert basic_product.get_item_id() == "B000001"
        details = basic_product.get_details()
        assert details["parent_asin"] == "B000001"
        assert details["title"] == "Organic Face Cream"
        assert details["price"] == "24.99"
        assert details["n_features"] == 3

    def test_hash_and_eq(self):
        p1 = AmazonProduct(parent_asin="B000001")
        p2 = AmazonProduct(parent_asin="B000001", title="Different")
        p3 = AmazonProduct(parent_asin="B000002")
        assert p1 == p2
        assert p1 != p3
        assert hash(p1) == hash(p2)
        assert hash(p1) != hash(p3)
        assert {p1, p2} == {p1}  # set deduplication

    def test_describe_concise(self, basic_product: AmazonProduct):
        desc = basic_product.describe(concise=True)
        assert "Organic Face Cream" in desc
        assert "NaturalBeauty" in desc
        assert "$24.99" in desc
        assert "|" in desc  # pipe-delimited

    def test_describe_verbose(self, basic_product: AmazonProduct):
        desc = basic_product.describe(concise=False)
        assert "Title: Organic Face Cream" in desc
        assert "Brand: NaturalBeauty" in desc
        assert "Organic ingredients" in desc
        assert "Fragrance-free" in desc

    def test_describe_show_rating(self, basic_product: AmazonProduct):
        desc = basic_product.describe(show_rating=True)
        assert "4.30/5" in desc
        assert "150 ratings" in desc

    def test_describe_with_reviews(self, basic_product: AmazonProduct):
        review = AmazonReview(
            review_id="u1_B000001",
            user_id="u1",
            parent_asin="B000001",
            rating=5.0,
            text="Best cream ever!",
            timestamp=datetime(2023, 1, 1),
        )
        basic_product.reviews = [review]
        desc = basic_product.describe(max_reviews=1)
        assert "Community User Reviews" in desc
        assert "Best cream ever!" in desc

    def test_describe_reviews_filtered_by_user(self, basic_product: AmazonProduct):
        review = AmazonReview(
            review_id="u1_B000001",
            user_id="u1",
            parent_asin="B000001",
            rating=5.0,
            text="Best cream ever!",
            timestamp=datetime(2023, 1, 1),
        )
        basic_product.reviews = [review]
        desc = basic_product.describe(max_reviews=5, filter_user_id="u1")
        assert "N/A" in desc  # all reviews filtered out

    def test_describe_reviews_filtered_by_cutoff(self, basic_product: AmazonProduct):
        review = AmazonReview(
            review_id="u1_B000001",
            user_id="u1",
            parent_asin="B000001",
            rating=5.0,
            text="Best cream ever!",
            timestamp=datetime(2023, 6, 1),
        )
        basic_product.reviews = [review]
        # Cutoff before the review
        desc = basic_product.describe(max_reviews=5, cutoff_date=datetime(2023, 1, 1))
        assert "N/A" in desc

    def test_describe_minimal_product(self):
        """Product with only parent_asin (everything else default)."""
        product = AmazonProduct(parent_asin="BAREBONES")
        desc = product.describe()
        # Should not crash -- might be empty or nearly empty
        assert isinstance(desc, str)

    def test_unlink_interactions_from_users(self, basic_product: AmazonProduct):
        r1 = AmazonReview(
            review_id="u1_B000001", user_id="u1", parent_asin="B000001",
            rating=5.0, text="Great!",
        )
        r2 = AmazonReview(
            review_id="u2_B000001", user_id="u2", parent_asin="B000001",
            rating=3.0, text="Okay.",
        )
        basic_product.reviews = [r1, r2]
        # Unlink reviews from user "u1"
        basic_product.unlink_interactions_from_users({"u1"})
        assert len(basic_product.reviews) == 1
        assert basic_product.reviews[0].user_id == "u2"

    def test_defaults(self):
        product = AmazonProduct(parent_asin="MINIMAL")
        assert product.title is None
        assert product.features == []
        assert product.description == []
        assert product.categories == []
        assert product.details == {}
        assert product.bought_together is None
        assert product.reviews == []


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

class TestFactories:
    """Tests for review_factory and product_factory."""

    def test_review_factory_from_dict(self):
        row = {
            "review_id": "u1_B000001",
            "user_id": "u1",
            "parent_asin": "B000001",
            "rating": 4.0,
            "title": "Nice",
            "text": "This is nice.",
            "timestamp": datetime(2023, 6, 1),
            "helpful_vote": 2,
            "verified_purchase": True,
            "asin": "B000001A",
        }
        review = review_factory(row)
        assert isinstance(review, AmazonReview)
        assert review.review_id == "u1_B000001"
        assert review.rating == 4.0
        assert review.timestamp == datetime(2023, 6, 1)

    def test_review_factory_timestamp_from_unix_ms(self):
        """Timestamp as integer (Unix ms) should be converted."""
        ts_ms = int(datetime(2023, 6, 1).timestamp() * 1000)
        row = {
            "review_id": "u1_B000001",
            "user_id": "u1",
            "parent_asin": "B000001",
            "rating": 3.0,
            "timestamp": ts_ms,
        }
        review = review_factory(row)
        assert isinstance(review.timestamp, datetime)
        assert review.timestamp.year == 2023

    def test_review_factory_minimal(self):
        row = {
            "review_id": "u2_B000002",
            "user_id": "u2",
            "parent_asin": "B000002",
            "rating": 1.0,
        }
        review = review_factory(row)
        assert review.text is None
        assert review.helpful_vote == 0

    def test_product_factory_from_dict(self):
        row = {
            "parent_asin": "B000001",
            "title": "Widget",
            "main_category": "Electronics",
            "average_rating": 4.1,
            "rating_number": 300,
            "features": ["Durable", "Lightweight"],
            "description": ["A versatile widget."],
            "price": 9.99,
            "store": "WidgetCo",
            "categories": ["Electronics", "Gadgets"],
            "details": {"Brand": "WidgetCo"},
            "bought_together": ["B000002"],
        }
        product = product_factory(row)
        assert isinstance(product, AmazonProduct)
        assert product.parent_asin == "B000001"
        assert product.features == ["Durable", "Lightweight"]
        assert product.bought_together == ["B000002"]

    def test_product_factory_none_lists_become_empty(self):
        """None values for list/dict fields should become empty containers."""
        row = {
            "parent_asin": "B000003",
            "features": None,
            "description": None,
            "categories": None,
            "details": None,
        }
        product = product_factory(row)
        assert product.features == []
        assert product.description == []
        assert product.categories == []
        assert product.details == {}


# ---------------------------------------------------------------------------
# _to_list() JSON string parsing
# ---------------------------------------------------------------------------

class TestToListJsonStrings:
    """Tests for _to_list() handling JSON strings from DuckDB.

    DuckDB returns JSON columns as plain strings via fetchdf(). The _to_list()
    helper must parse these rather than iterating character-by-character.
    """

    def test_json_string_categories(self):
        """JSON array string should be parsed, not iterated char-by-char."""
        result = _to_list('["CDs & Vinyl","Rock"]')
        assert result == ["CDs & Vinyl", "Rock"]

    def test_json_string_description(self):
        """JSON array of description paragraphs should parse correctly."""
        result = _to_list('["Description paragraph 1","Paragraph 2"]')
        assert result == ["Description paragraph 1", "Paragraph 2"]

    def test_json_string_empty_array(self):
        """Empty JSON array string should return empty list."""
        result = _to_list("[]")
        assert result == []

    def test_none_returns_empty_list(self):
        """None should return an empty list (existing behavior)."""
        assert _to_list(None) == []

    def test_regular_list_passthrough(self):
        """A regular Python list of strings keeps its elements."""
        original = ["a", "b", "c"]
        assert _to_list(original) == original

    def test_list_elements_coerced(self):
        """Non-string elements become strings; missing elements are dropped; nested lists are an error."""
        assert _to_list(["a", None, 3, float("nan")]) == ["a", "3"]
        with pytest.raises(AmazonMetadataParseError):
            _to_list(["a", ["nested"]])
        with pytest.raises(AmazonMetadataParseError):
            _to_list('["a", ["nested"]]')

    def test_numpy_array(self):
        """Numpy arrays should be coerced to plain lists (existing behavior)."""
        np = pytest.importorskip("numpy")
        arr = np.array(["x", "y"])
        result = _to_list(arr)
        assert result == ["x", "y"]
        assert isinstance(result, list)

    def test_plain_non_json_string(self, caplog):
        """A plain non-JSON string is kept whole and reported; it is never split into characters."""
        with caplog.at_level("WARNING", logger="llms_for_md.amazon_data.schema"):
            result = _to_list("hello", field_name="features")
        assert result == ["hello"]
        assert any("features" in rec.getMessage() for rec in caplog.records)
        with pytest.raises(AmazonMetadataParseError):
            _to_list("hello", strict=True)

    def test_strict_mode_from_environment(self, monkeypatch):
        monkeypatch.setenv(STRICT_PARSE_ENV, "1")
        with pytest.raises(AmazonMetadataParseError):
            _to_list("hello")
        with pytest.raises(AmazonMetadataParseError):
            _to_dict("{'Brand': 'Sony'}")

    def test_json_null_string(self):
        assert _to_list("null") == []

    def test_json_scalar_strings(self):
        assert _to_list('"Rock"') == ["Rock"]
        assert _to_list("123") == ["123"]

    def test_json_object_string_kept_whole(self, caplog):
        with caplog.at_level("WARNING", logger="llms_for_md.amazon_data.schema"):
            assert _to_list('{"a":1}') == ['{"a":1}']
        assert caplog.records

    def test_python_repr_string_kept_whole(self, caplog):
        value = "['CDs & Vinyl', 'Rock']"
        with caplog.at_level("WARNING", logger="llms_for_md.amazon_data.schema"):
            assert _to_list(value) == [value]
        assert caplog.records

    def test_bytes(self):
        assert _to_list(b'["a","b"]') == ["a", "b"]

    def test_json_array_with_null_element(self):
        assert _to_list('["a",null]') == ["a"]

    def test_nan_and_pd_na(self):
        pd = pytest.importorskip("pandas")
        assert _to_list(float("nan")) == []
        assert _to_list(pd.NA) == []

    def test_fallback_counter_per_field(self):
        before = PARSE_FALLBACK_COUNTS.get("list:counter_test_field", 0)
        _to_list("x y z", field_name="counter_test_field")
        _to_list("x y z", field_name="counter_test_field")
        assert PARSE_FALLBACK_COUNTS["list:counter_test_field"] == before + 2

    @pytest.mark.parametrize("value", ["hello", "null", '"Rock"', "123", '{"a":1}', "['a', 'b']", "[]", '["ab"]'])
    def test_never_char_split(self, value):
        """No string input may come back as its characters."""
        result = _to_list(value)
        assert result != list(value) or len(value) <= 1

    def test_json_string_single_element(self):
        """Single-element JSON array should parse correctly."""
        result = _to_list('["only one"]')
        assert result == ["only one"]

    def test_json_string_with_special_chars(self):
        """JSON array with special characters should parse correctly."""
        result = _to_list('["R&B","Children\'s Music"]')
        assert result == ["R&B", "Children's Music"]


# ---------------------------------------------------------------------------
# _to_dict() JSON string parsing
# ---------------------------------------------------------------------------

class TestToDictJsonStrings:
    """Tests for _to_dict() handling JSON strings from DuckDB.

    DuckDB returns JSON columns as plain strings via fetchdf(). The _to_dict()
    helper must parse these rather than returning {}.
    """

    def test_json_string_dict(self):
        """JSON object string should be parsed into a dict."""
        result = _to_dict('{"Brand":"Sony","Label":"Epic"}')
        assert result == {"Brand": "Sony", "Label": "Epic"}

    def test_json_string_empty_object(self):
        """Empty JSON object string should return empty dict."""
        result = _to_dict("{}")
        assert result == {}

    def test_none_returns_empty_dict(self):
        """None should return an empty dict (existing behavior)."""
        assert _to_dict(None) == {}

    def test_regular_dict_passthrough(self):
        """A regular Python dict should be returned as-is (existing behavior)."""
        original = {"a": 1}
        assert _to_dict(original) is original

    def test_invalid_json_string(self, caplog):
        """Invalid JSON string should fall back to empty dict, with a warning (strict mode raises)."""
        with caplog.at_level("WARNING", logger="llms_for_md.amazon_data.schema"):
            result = _to_dict("not valid json", field_name="details")
        assert result == {}
        assert any("details" in rec.getMessage() for rec in caplog.records)
        with pytest.raises(AmazonMetadataParseError):
            _to_dict("not valid json", strict=True)

    def test_python_repr_string(self, caplog):
        with caplog.at_level("WARNING", logger="llms_for_md.amazon_data.schema"):
            assert _to_dict("{'Brand': 'Sony'}") == {}
        assert caplog.records

    def test_json_null_and_missing(self):
        pd = pytest.importorskip("pandas")
        assert _to_dict("null") == {}
        assert _to_dict(float("nan")) == {}
        assert _to_dict(pd.NA) == {}

    def test_json_scalar_array_string(self, caplog):
        with caplog.at_level("WARNING", logger="llms_for_md.amazon_data.schema"):
            assert _to_dict("[1]") == {}
        assert caplog.records

    def test_json_string_nested(self):
        """JSON object with nested values should parse correctly."""
        result = _to_dict('{"Brand":"Sony","Dimensions":{"W":10,"H":5}}')
        assert result == {"Brand": "Sony", "Dimensions": {"W": 10, "H": 5}}

    def test_json_array_string_returns_empty_dict(self):
        """A JSON array string is not a dict, should return empty dict."""
        result = _to_dict('["a","b"]')
        assert result == {}


# ---------------------------------------------------------------------------
# product_factory() with JSON string fields (integration)
# ---------------------------------------------------------------------------

class TestProductFactoryJsonStrings:
    """Integration tests for product_factory() with JSON string fields."""

    def test_json_string_fields_parsed(self):
        """product_factory should parse JSON string fields correctly."""
        row = {
            "parent_asin": "B001TEST",
            "title": "Test Album",
            "main_category": "CDs & Vinyl",
            "average_rating": 4.5,
            "rating_number": 100,
            "features": '["Remastered","Bonus tracks"]',
            "description": '["A great album.","Includes rare demos."]',
            "price": "9.99",
            "store": "MusicStore",
            "categories": '["CDs & Vinyl","Rock"]',
            "details": '{"Brand":"Sony","Label":"Epic","Number of Discs":"1"}',
            "bought_together": None,
        }

        product = product_factory(row)

        assert isinstance(product, AmazonProduct)
        assert product.categories == ["CDs & Vinyl", "Rock"]
        assert product.features == ["Remastered", "Bonus tracks"]
        assert product.description == ["A great album.", "Includes rare demos."]
        assert product.details == {
            "Brand": "Sony",
            "Label": "Epic",
            "Number of Discs": "1",
        }


# ---------------------------------------------------------------------------
# product_factory(): missing scalars, and describe() from string-typed JSON columns
# ---------------------------------------------------------------------------

CHAR_SPLIT_SIGNATURES = ("Categories: [, ", "Features: [; ", "Description: [ ", "Description:\n[ ", "  - [\n  - ")


def assert_no_char_split_signature(text: str) -> None:
    """Renders of char-split list fields must not appear in ``text``."""
    for signature in CHAR_SPLIT_SIGNATURES:
        assert signature not in text, f"char-split signature {signature!r} in: {text[:300]!r}"
    # A run of one-character feature bullets ("  - a" lines).
    lines = text.split("\n")
    run = 0
    for line in lines:
        run = run + 1 if (line.startswith("  - ") and len(line) == 5) else 0
        assert run < 4, f"run of one-character bullets in: {text[:300]!r}"


def _json_string_row() -> dict:
    """A product row as DuckDB ``fetchdf()`` returns it: JSON columns are ``str``."""
    return {
        "parent_asin": "B00JSON",
        "title": "Greatest Hits",
        "main_category": "Digital Music",
        "average_rating": 4.6,
        "rating_number": 321,
        "features": '["Budget Collection of their Greatest Hits.","Remastered"]',
        "description": '["London native Michael Kiwanuka.","Second paragraph."]',
        "price": "22.11",
        "store": "Epic",
        "categories": '["CDs & Vinyl","R&B","Funk"]',
        "details": '{"Brand":"Sony","Label":"Epic"}',
        "bought_together": None,
    }


class TestProductFactoryProductionTypes:
    def test_missing_scalars(self):
        pd = pytest.importorskip("pandas")
        row = _json_string_row()
        row.update(title=float("nan"), store=pd.NA, price=float("nan"), main_category=None,
                   average_rating=float("nan"), rating_number=pd.NA)
        product = product_factory(row)
        assert product.title is None
        assert product.store is None
        assert product.price is None
        assert product.main_category is None
        assert product.average_rating is None
        assert product.rating_number is None
        assert "nan" not in product.describe().lower()
        assert "<NA>" not in product.describe()

    def test_rating_number_is_int(self):
        np = pytest.importorskip("numpy")
        row = _json_string_row()
        row["rating_number"] = np.float64(321.0)
        product = product_factory(row)
        assert product.rating_number == 321 and isinstance(product.rating_number, int)

    def test_describe_full_from_json_strings(self):
        product = product_factory(_json_string_row())
        text = product.describe()
        assert_no_char_split_signature(text)
        assert "- Categories: CDs & Vinyl, R&B, Funk;" in text
        assert "  - Budget Collection of their Greatest Hits." in text
        assert "London native Michael Kiwanuka. Second paragraph." in text
        assert "- Brand: Sony;" in text

    def test_describe_concise_from_json_strings(self):
        product = product_factory(_json_string_row())
        text = product.describe(concise=True)
        assert_no_char_split_signature(text)
        assert "Categories: CDs & Vinyl, R&B, Funk" in text
        assert "Features: Budget Collection of their Greatest Hits.; Remastered" in text

    def test_signature_helper_detects_char_split_renders(self):
        """The helper itself must flag the render of char-split fields."""
        row = _json_string_row()
        char_split = AmazonProduct(
            parent_asin="B00JSON", title="Greatest Hits", main_category="Digital Music",
            categories=list(row["categories"]), features=list(row["features"]),
            description=list(row["description"]), details={},
        )
        for concise in (False, True):
            with pytest.raises(AssertionError):
                assert_no_char_split_signature(char_split.describe(concise=concise))
