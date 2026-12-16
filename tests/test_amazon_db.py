"""Tests for llms_for_md.amazon_data.db (AmazonDB) using a temp DuckDB file."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from llms_for_md.amazon_data.db import AmazonDB


# ---------------------------------------------------------------------------
# Helper: create a small DuckDB database with test data
# ---------------------------------------------------------------------------

_SCHEMA_DDL = {
    # The hand-written DDL these tests used before November 2026: list columns as VARCHAR[] (numpy arrays in
    # fetchdf()). Kept so the array path of the parser stays covered.
    "varchar_array": {
        "product": """
            CREATE TABLE product (
                parent_asin VARCHAR PRIMARY KEY, title VARCHAR, main_category VARCHAR, average_rating DOUBLE,
                rating_number INTEGER, features VARCHAR[], description VARCHAR[], price VARCHAR, store VARCHAR,
                categories VARCHAR[], details JSON, bought_together VARCHAR[]
            )
        """,
        "review": """
            CREATE TABLE review (
                user_id VARCHAR, parent_asin VARCHAR, asin VARCHAR, rating DOUBLE, title VARCHAR, text VARCHAR,
                timestamp TIMESTAMP, helpful_vote INTEGER, verified_purchase BOOLEAN
            )
        """,
    },
}

DDL_VARIANTS = ("production_json", "varchar_array")

_PRODUCT_ROWS = [
    ("B001", "Face Cream", "All Beauty", 4.5, 100, ["Organic", "SPF 30"], ["A gentle cream."], "19.99", "BeautyCo",
     ["Beauty", "Skincare"], {"Brand": "BeautyCo"}),
    ("B002", "Hair Oil", "All Beauty", 3.8, 50, ["Natural oils"], ["Nourishing hair oil."], "12.99", "HairCare",
     ["Beauty", "Haircare"], {"Brand": "HairCare"}),
    ("B003", "Laptop Stand", "Electronics", 4.2, 200, ["Adjustable", "Aluminum"], ["Sturdy stand."], "39.99",
     "TechGear", ["Electronics", "Accessories"], {"Brand": "TechGear"}),
]


def _create_test_db(db_path: Path, ddl: str = "production_json") -> None:
    """Create a minimal DuckDB database for testing.

    ``ddl="production_json"`` uses the DDL of the real ingestion (``ingest_amazon_data``): ``features``,
    ``description``, ``categories`` and ``details`` are ``JSON`` columns, which ``fetchdf()`` returns as ``str``
    and the parser must decode. ``ddl="varchar_array"`` is a test-only DDL with array columns.
    """
    import json

    con = duckdb.connect(str(db_path))

    if ddl == "production_json":
        from ingest_amazon_data import _create_tables_if_not_exist

        _create_tables_if_not_exist(con)

        def encode(value):
            return json.dumps(value)
    else:
        con.execute(_SCHEMA_DDL[ddl]["product"])
        con.execute(_SCHEMA_DDL[ddl]["review"])

        def encode(value):
            return value

    for asin, title, cat, avg, cnt, features, description, price, store, categories, details in _PRODUCT_ROWS:
        con.execute(
            "INSERT INTO product (parent_asin, title, main_category, average_rating, rating_number, features, "
            "description, price, store, categories, details, bought_together) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            [asin, title, cat, avg, cnt, encode(features), encode(description), price, store, encode(categories),
             json.dumps(details)],
        )

    # Insert reviews -- u1 reviews B001 and B002 (Beauty); u2 reviews B001 and B003
    # All reviews have verified_purchase=true and text >= 500 chars
    long_text_1 = "This face cream is amazing. " * 30  # ~810 chars
    long_text_2 = "The hair oil works wonders. " * 30  # ~840 chars
    long_text_3 = "Great laptop stand for work. " * 30  # ~870 chars
    short_text = "Good."  # Too short for default filter

    con.execute("""
        INSERT INTO review (user_id, parent_asin, asin, rating, title, text, timestamp, helpful_vote,
                            verified_purchase) VALUES
        ('u1', 'B001', 'B001A', 5.0, 'Love it', ?, '2023-01-15 10:00:00', 3, true),
        ('u1', 'B002', 'B002A', 3.0, 'Okay', ?, '2023-02-20 10:00:00', 1, true),
        ('u2', 'B001', 'B001B', 4.0, 'Nice', ?, '2023-03-10 10:00:00', 0, true),
        ('u2', 'B003', 'B003A', 5.0, 'Perfect', ?, '2023-04-05 10:00:00', 10, true),
        ('u3', 'B001', 'B001C', 2.0, 'Meh', ?, '2023-05-01 10:00:00', 0, false)
    """, [long_text_1, long_text_2, long_text_1, long_text_3, short_text])

    # Add a duplicate review for u1/B001 (older timestamp) -- should be deduped
    con.execute("""
        INSERT INTO review (user_id, parent_asin, asin, rating, title, text, timestamp, helpful_vote,
                            verified_purchase) VALUES
        ('u1', 'B001', 'B001A', 3.0, 'First try', ?, '2022-06-01 10:00:00', 0, true)
    """, [long_text_1])

    con.close()


@pytest.fixture(params=DDL_VARIANTS)
def test_db_path(tmp_path: Path, request) -> Path:
    db_path = tmp_path / "test_amazon.db"
    _create_test_db(db_path, ddl=request.param)
    return db_path


@pytest.fixture
def production_db_path(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_amazon_production.db"
    _create_test_db(db_path, ddl="production_json")
    return db_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAmazonDB:
    """Integration tests for AmazonDB."""

    def test_initialize_loads_data(self, test_db_path: Path):
        """Full initialize() should load interactions, items, users, and relationships."""
        db = AmazonDB(
            db_path=test_db_path,
            category="All Beauty",
            verified_purchase_only=True,
        )
        db.initialize()

        # Items: B001 and B002 are in All Beauty
        assert len(db.items_map) == 2
        assert "B001" in db.items_map
        assert "B002" in db.items_map
        assert "B003" not in db.items_map  # Electronics

    def test_category_filter(self, test_db_path: Path):
        """Category filter should restrict products and reviews."""
        db = AmazonDB(
            db_path=test_db_path,
            category="Electronics",
            verified_purchase_only=True,
        )
        db.initialize()

        assert len(db.items_map) == 1
        assert "B003" in db.items_map

    def test_no_category_loads_all(self, test_db_path: Path):
        """No category filter should load all products."""
        db = AmazonDB(
            db_path=test_db_path,
            category=None,
            verified_purchase_only=True,
        )
        db.initialize()

        assert len(db.items_map) == 3

    def test_verified_purchase_filter(self, test_db_path: Path):
        """verified_purchase_only=True should exclude unverified reviews."""
        db = AmazonDB(
            db_path=test_db_path,
            category=None,
            verified_purchase_only=True,
        )
        db.initialize()

        # u3's review is not verified -- should be excluded
        assert "u3" not in db.users_map

    def test_no_text_length_filter(self, test_db_path: Path):
        """All reviews should be loaded regardless of text length."""
        db = AmazonDB(
            db_path=test_db_path,
            category=None,
            verified_purchase_only=False,
        )
        db.initialize()

        # u3's review text is "Good." (5 chars) -- should now be included
        assert "u3" in db.users_map

    def test_deduplication(self, test_db_path: Path):
        """Duplicate (user_id, parent_asin) pairs should be deduped, keeping most recent."""
        db = AmazonDB(
            db_path=test_db_path,
            category="All Beauty",
            verified_purchase_only=True,
        )
        db.initialize()

        # u1 has two reviews for B001 in the data -- only the latest should remain
        u1 = db.users_map.get("u1")
        assert u1 is not None
        u1_b001_reviews = [
            r for r in u1.get_interactions_sorted()
            if r.parent_asin == "B001"
        ]
        assert len(u1_b001_reviews) == 1
        # The kept review should be the newer one (2023-01-15, rating=5.0)
        assert u1_b001_reviews[0].rating == 5.0

    def test_users_constructed_from_reviews(self, test_db_path: Path):
        """Users should be constructed entirely from review history."""
        db = AmazonDB(
            db_path=test_db_path,
            category="All Beauty",
            verified_purchase_only=True,
        )
        db.initialize()

        # u1 reviews B001 and B002 (both All Beauty)
        assert "u1" in db.users_map
        u1 = db.users_map["u1"]
        assert len(u1.get_interactions_sorted()) == 2

        # u2 reviews B001 (All Beauty) -- B003 is Electronics, filtered out
        assert "u2" in db.users_map
        u2 = db.users_map["u2"]
        # u2 reviewed B001 in All Beauty context
        u2_items = {p.parent_asin for p in u2.get_items()}
        assert "B001" in u2_items

    def test_populate_relationships(self, test_db_path: Path):
        """Products should have linked reviews after populate_relationships."""
        db = AmazonDB(
            db_path=test_db_path,
            category="All Beauty",
            verified_purchase_only=True,
        )
        db.initialize()

        product_b001 = db.items_map["B001"]
        # Should have reviews linked (reviews with text > 10 chars)
        assert len(product_b001.reviews) > 0

    def test_extras_property(self, test_db_path: Path):
        db = AmazonDB(
            db_path=test_db_path,
            category="All Beauty",
            verified_purchase_only=True,
        )
        extras = db.extras
        assert extras["category"] == "All Beauty"
        assert extras["verified_purchase_only"] is True
        assert "min_review_text_length" not in extras


# ---------------------------------------------------------------------------
# Products loaded from the production DDL (JSON columns arrive as str)
# ---------------------------------------------------------------------------

def _undecoded_to_list(value, **_kwargs):
    """A ``_to_list`` that does not decode JSON: a JSON string becomes its characters."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except (TypeError, ValueError):
        return []


def _undecoded_to_dict(value, **_kwargs):
    """A ``_to_dict`` that does not decode JSON: a JSON string becomes ``{}``."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return {}


class TestProductionTypedProducts:
    def test_json_columns_arrive_as_strings(self, production_db_path: Path):
        """Why the parser must decode: fetchdf() returns the JSON columns as str."""
        con = duckdb.connect(str(production_db_path), read_only=True)
        try:
            row = con.execute("SELECT * FROM product WHERE parent_asin = 'B001'").fetchdf().iloc[0].to_dict()
        finally:
            con.close()
        for column in ("features", "description", "categories", "details"):
            assert isinstance(row[column], str), column

    def test_fields_are_parsed(self, test_db_path: Path):
        db = AmazonDB(db_path=test_db_path, category="All Beauty", verified_purchase_only=True)
        db.initialize()
        product = db.items_map["B001"]
        assert product.categories == ["Beauty", "Skincare"]
        assert product.features == ["Organic", "SPF 30"]
        assert product.description == ["A gentle cream."]
        assert product.details == {"Brand": "BeautyCo"}
        for value in (product.categories, product.features, product.description):
            assert isinstance(value, list) and all(isinstance(elem, str) for elem in value)

    def test_describe_is_clean(self, test_db_path: Path):
        from test_amazon_schema import assert_no_char_split_signature

        db = AmazonDB(db_path=test_db_path, category="All Beauty", verified_purchase_only=True)
        db.initialize()
        product = db.items_map["B001"]
        full = product.describe()
        concise = product.describe(concise=True)
        assert_no_char_split_signature(full)
        assert_no_char_split_signature(concise)
        assert "- Categories: Beauty, Skincare;" in full
        assert "Features: Organic; SPF 30" in concise
        assert "A gentle cream." in full

    def test_undecoded_parser_is_refused_by_load_products(self, production_db_path: Path, monkeypatch):
        """Mutation test: with a parser that does not decode JSON, loading products must fail loudly."""
        from llms_for_md.amazon_data import schema
        from llms_for_md.amazon_data.integrity import MalformedAmazonMetadataError
        from llms_for_md.amazon_data.loader import load_products

        monkeypatch.setattr(schema, "_to_list", _undecoded_to_list)
        monkeypatch.setattr(schema, "_to_dict", _undecoded_to_dict)
        con = duckdb.connect(str(production_db_path), read_only=True)
        try:
            with pytest.raises(MalformedAmazonMetadataError, match="char-split"):
                load_products(con, category="All Beauty")
        finally:
            con.close()
