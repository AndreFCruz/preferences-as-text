"""Schema for Amazon Reviews 2023 dataset data.

Data extracted from: https://amazon-reviews-2023.github.io
(Hou et al., "Bridging Language and Items for Retrieval and Recommendation",
arXiv:2403.03952, 2024)

Classes
-------
AmazonReview : BaseInteraction
    Maps to review JSONL files (e.g., ``All_Beauty.jsonl``).
AmazonProduct : BaseItem
    Maps to product metadata JSONL files (e.g., ``meta_All_Beauty.jsonl``).
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from ..generic_data import BaseInteraction, BaseItem

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AmazonReview -- interaction (review) dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class AmazonReview(BaseInteraction):
    """A single Amazon product review.

    Attributes
    ----------
    review_id : str
        Synthetic ID ``f"{user_id}_{parent_asin}"`` (unique after dedup).
    user_id : str
        Anonymized reviewer identifier.
    parent_asin : str
        Parent product ASIN (**join key** to product metadata).
    rating : float
        Star rating (1.0--5.0).
    title : str | None
        Review headline / title.
    text : str | None
        Review body text.
    timestamp : datetime
        Review date (converted from Unix milliseconds).
    helpful_vote : int
        Number of helpful votes on this review.
    verified_purchase : bool
        Whether the reviewer actually purchased the item.
    asin : str | None
        Variant-level ASIN (kept for reference; not used as join key).
    """

    review_id: str
    user_id: str
    parent_asin: str
    rating: float

    title: str | None = None
    text: str | None = None
    timestamp: datetime | None = None
    helpful_vote: int = 0
    verified_purchase: bool = False
    asin: str | None = None

    # ------------------------------------------------------------------
    # BaseInteraction abstract method implementations
    # ------------------------------------------------------------------
    def get_interaction_id(self) -> str:
        return self.review_id

    def get_user_id(self) -> str:
        return self.user_id

    def get_item_id(self) -> str:
        return self.parent_asin

    def get_date_updated(self) -> datetime | None:
        return self.timestamp

    def get_details(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "user_id": self.user_id,
            "parent_asin": self.parent_asin,
            "rating": self.rating,
            "text_length": len(self.text) if self.text else None,
            "helpful_vote": self.helpful_vote,
            "verified_purchase": self.verified_purchase,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }

    def get_rating_value(self) -> float | None:
        return self.rating

    def get_review_text(self) -> str | None:
        return self.text

    def delete_review_text(self) -> "AmazonReview":
        """Return a copy of this review with text and title removed."""
        return replace(self, text=None, title=None)

    def describe(self, max_review_length: int = 10_000) -> str:
        """Generate a concise textual summary of the review.

        Parameters
        ----------
        max_review_length : int, optional
            Maximum number of characters for the review text. Default 10,000.

        Returns
        -------
        str
            Pipe-delimited summary of the review.
        """
        parts: list[str] = []

        # Review text (optionally truncated)
        if self.text:
            cleaned = self.text.strip().replace("\n", " ").replace("   ", " ")
            if max_review_length is not None and len(cleaned) > max_review_length:
                cleaned = cleaned[: max_review_length - 3].rstrip() + "..."
            if self.title:
                parts.append(f"Review: [{self.title}] {cleaned}")
            else:
                parts.append(f"Review: {cleaned}")
        elif self.title:
            parts.append(f"Review: [{self.title}]")

        # Helpful votes
        if self.helpful_vote and self.helpful_vote > 0:
            parts.append(f"Helpful votes: {self.helpful_vote}")

        # Verified badge
        if self.verified_purchase:
            parts.append("Verified purchase")

        # Rating
        parts.append(f"User rating: {self.rating:.0f} (out of 5)")

        return " | ".join(parts) if parts else "Empty review"


# ---------------------------------------------------------------------------
# AmazonProduct -- item (product metadata) dataclass
# ---------------------------------------------------------------------------

@dataclass
class AmazonProduct(BaseItem):
    """Amazon product metadata.

    Attributes
    ----------
    parent_asin : str
        Parent ASIN (**join key**); groups product variants.
    title : str | None
        Product title.
    main_category : str | None
        Top-level Amazon category (e.g. "All Beauty").
    average_rating : float | None
        Average star rating across all reviews.
    rating_number : int | None
        Total number of ratings.
    features : list[str]
        Bullet-point product features.
    description : list[str]
        Product description paragraphs.
    price : str | None
        Product price as it appears in the source data.  May be a plain
        number (``"24.99"``) or a descriptive string (``"from 3.40"``).
    store : str | None
        Seller / brand store name.
    categories : list[str]
        Category hierarchy.
    details : dict[str, Any]
        Freeform product details (brand, dimensions, etc.).
    bought_together : list[str] | None
        Frequently bought-together items.
    reviews : list[AmazonReview]
        Community reviews linked during relationship population.
    """

    parent_asin: str
    title: str | None = None
    main_category: str | None = None
    average_rating: float | None = None
    rating_number: int | None = None
    features: list[str] = field(default_factory=list)
    description: list[str] = field(default_factory=list)
    price: str | None = None
    store: str | None = None
    categories: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    bought_together: list[str] | None = None

    # Mutable relationship populated after construction
    reviews: list[AmazonReview] = field(default_factory=list)

    def __hash__(self) -> int:
        return hash(self.parent_asin)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AmazonProduct):
            return NotImplemented
        return self.parent_asin == other.parent_asin

    # ------------------------------------------------------------------
    # BaseItem abstract method implementations
    # ------------------------------------------------------------------
    def get_item_id(self) -> str:
        return self.parent_asin

    def get_details(self) -> dict[str, Any]:
        return {
            "parent_asin": self.parent_asin,
            "title": self.title,
            "main_category": self.main_category,
            "average_rating": self.average_rating,
            "rating_number": self.rating_number,
            "n_features": len(self.features),
            "n_description_paragraphs": len(self.description),
            "price": self.price,
            "store": self.store,
        }

    def describe(  # noqa: C901
        self,
        *,
        cutoff_date: datetime | None = None,
        max_reviews: int = 0,
        show_rating: bool = False,
        concise: bool = False,
        filter_user_id: str | None = None,
    ) -> str:
        """Generate a description of the product suitable for LLM prompts.

        Parameters
        ----------
        cutoff_date : datetime, optional
            Reviews after this date are excluded.
        max_reviews : int, optional
            Maximum number of community reviews to append. Default 0.
        show_rating : bool, optional
            Whether to include the aggregate rating.
        concise : bool, optional
            If True, return a shorter pipe-delimited description.
        filter_user_id : str, optional
            Exclude reviews from this user (for eval isolation).

        Returns
        -------
        str
            Textual product description.
        """
        parts: list[str] = []

        # Title
        if self.title:
            parts.append(f"Title: {self.title}")

        # Brand / store
        brand = self.details.get("Brand") or self.details.get("brand") or self.store
        if brand:
            parts.append(f"Brand: {brand}")

        # Categories
        if self.categories:
            parts.append(f"Categories: {', '.join(self.categories)}")
        elif self.main_category:
            parts.append(f"Category: {self.main_category}")

        # Price (stored as string; may be plain number or e.g. "from 3.40")
        if self.price is not None:
            parts.append(f"Price: ${self.price}")

        # Rating
        if show_rating and self.average_rating is not None:
            if self.rating_number is not None:
                parts.append(
                    f"Rating: {self.average_rating:.2f}/5 ({self.rating_number} ratings)"
                )
            else:
                parts.append(f"Rating: {self.average_rating:.2f}/5")

        # Features (bullet points)
        if self.features:
            if concise:
                features_str = "; ".join(self.features[:3])
                parts.append(f"Features: {features_str}")
            else:
                features_str = "\n".join(f"  - {f}" for f in self.features)
                parts.append(f"Features:\n{features_str}")

        # Description
        if self.description:
            desc_text = " ".join(self.description).strip()
            if desc_text:
                desc_text = desc_text.replace("\n", " ").replace("   ", " ")
                max_chars = 2_500 if concise else 5_000
                if len(desc_text) > max_chars:
                    desc_text = desc_text[: max_chars - 3].rstrip() + "..."
                if concise:
                    parts.append(f"Description: {desc_text}")
                else:
                    parts.append(f"Description:\n{desc_text}")

        # Community reviews (optional)
        if max_reviews > 0 and self.reviews:
            reviews_to_consider = [
                r for r in self.reviews
                if (
                    r.text
                    and r.get_date_updated()
                    and (cutoff_date is None or r.get_date_updated() < cutoff_date)
                    and (filter_user_id is None or r.get_user_id() != filter_user_id)
                )
            ]
            # Sort by helpful votes descending
            reviews_to_consider = sorted(
                reviews_to_consider,
                key=lambda x: x.helpful_vote if x.helpful_vote else 0,
                reverse=True,
            )
            reviews_to_consider = reviews_to_consider[:max_reviews]

            if reviews_to_consider:
                review_texts = [
                    f"\t{i + 1}. {r.describe()}."
                    for i, r in enumerate(reviews_to_consider)
                ]
                reviews_str = "\n".join(review_texts)
                parts.append(f"Community User Reviews:\n{reviews_str}")
            else:
                parts.append("Community User Reviews: N/A (no reviews found).")

        # Format output
        if not concise:
            return "\n".join(f"- {p};" for p in parts)
        else:
            return " | ".join(
                p.replace("\n", " | ").replace("  ", " ") for p in parts
            )

    def unlink_interactions_from_users(
        self, users: set[str] | list[str]
    ) -> None:
        """Remove reviews authored by the given users."""
        self.reviews = [
            review
            for review in self.reviews
            if review.get_user_id() not in users
        ]


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def _to_str_or_none(value) -> str | None:
    """Coerce a value to ``str`` or ``None``.

    Handles ``float('nan')`` values that pandas produces for NULL VARCHAR
    columns read from DuckDB.
    """
    if value is None:
        return None
    if isinstance(value, float):
        # pandas represents SQL NULL as float NaN
        return None if math.isnan(value) else str(value)
    if type(value).__name__ in ("NAType", "NaTType"):  # pd.NA / pd.NaT
        return None
    return str(value) if not isinstance(value, str) else value


def review_factory(row: dict) -> AmazonReview:
    """Construct an AmazonReview from a dictionary (e.g. a DuckDB row).

    Parameters
    ----------
    row : dict
        Dictionary with review fields.  The ``timestamp`` field may be a
        ``datetime`` or an integer (Unix milliseconds).

    Returns
    -------
    AmazonReview
    """
    # Handle timestamp conversion
    ts = row.get("timestamp")
    if ts is not None and not isinstance(ts, datetime):
        ts = datetime.fromtimestamp(int(ts) / 1000)

    return AmazonReview(
        review_id=row["review_id"],
        user_id=row["user_id"],
        parent_asin=row["parent_asin"],
        rating=float(row["rating"]),
        title=_to_str_or_none(row.get("title")),
        text=_to_str_or_none(row.get("text")),
        timestamp=ts,
        helpful_vote=int(row.get("helpful_vote", 0) or 0),
        verified_purchase=bool(row.get("verified_purchase", False)),
        asin=row.get("asin"),
    )


#: Set to "1" to make :func:`_to_list` / :func:`_to_dict` raise on a value they cannot parse cleanly
#: (instead of the logged fallback).
STRICT_PARSE_ENV = "LLMS_FOR_MD_AMAZON_STRICT_PARSE"

#: How many unparseable values were seen per field in this process (see :func:`_report_unparseable`).
PARSE_FALLBACK_COUNTS: dict[str, int] = {}

_MAX_FALLBACK_WARNINGS_PER_FIELD = 5


class AmazonMetadataParseError(ValueError):
    """A product metadata value that cannot be parsed into a list / dict (strict mode, or a nested list)."""


def _strict_parse(strict: bool | None) -> bool:
    if strict is not None:
        return strict
    return os.environ.get(STRICT_PARSE_ENV, "").strip().lower() in ("1", "true", "yes")


def _is_missing(value) -> bool:
    """``None``, float NaN or ``pd.NA`` (pandas' markers for SQL NULL)."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return type(value).__name__ in ("NAType", "NaTType")


def _report_unparseable(kind: str, value, field_name: str | None, strict: bool | None) -> None:
    """Count and log a value that fell through to the fallback; raise in strict mode."""
    key = f"{kind}:{field_name or '?'}"
    count = PARSE_FALLBACK_COUNTS.get(key, 0) + 1
    PARSE_FALLBACK_COUNTS[key] = count
    preview = repr(value)
    if len(preview) > 120:
        preview = preview[:117] + "..."
    msg = (
        f"Amazon product field {field_name or '?'!r}: cannot parse {type(value).__name__} value as a JSON "
        f"{kind} ({preview}); occurrence {count} for this field"
    )
    if _strict_parse(strict):
        raise AmazonMetadataParseError(msg)
    if count <= _MAX_FALLBACK_WARNINGS_PER_FIELD or count % 1000 == 0:
        logger.warning("%s. Kept as a single element / dropped; it is never split into characters.", msg)


def _coerce_list_elements(values, field_name: str | None) -> list[str]:
    """Elements as ``str``; missing elements dropped; nested lists are an error."""
    out: list[str] = []
    for elem in values:
        if _is_missing(elem):
            continue
        if isinstance(elem, str):
            out.append(elem)
        elif isinstance(elem, (list, tuple, dict)) or hasattr(elem, "tolist"):
            raise AmazonMetadataParseError(
                f"Amazon product field {field_name or '?'!r}: nested {type(elem).__name__} inside a list value"
            )
        else:
            out.append(str(elem))
    return out


def _to_list(value, *, field_name: str | None = None, strict: bool | None = None) -> list[str]:  # noqa: C901
    """Coerce a product metadata value to a ``list[str]``.

    DuckDB ``fetchdf()`` returns ``JSON`` columns as ``str``, so the string is parsed as JSON. A string is **never**
    split into characters: a value that is not a JSON array is kept as one element and
    reported (WARNING with a per-field counter; ``AmazonMetadataParseError`` in strict mode, see
    :data:`STRICT_PARSE_ENV`).

    - ``None`` / NaN / ``pd.NA`` / JSON ``null`` -> ``[]``
    - ``bytes`` -> decoded, then handled as a string
    - JSON array -> its elements as ``str`` (``None`` dropped; a nested list raises)
    - JSON scalar -> ``[str(scalar)]``
    - JSON object or invalid JSON -> ``[value]`` + warning
    - ``list`` / ``tuple`` / numpy array -> elements coerced as above
    """
    if _is_missing(value):
        return []
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            _report_unparseable("list", value, field_name, strict)
            return [value]
        if parsed is None:
            return []
        if isinstance(parsed, list):
            return _coerce_list_elements(parsed, field_name)
        if isinstance(parsed, dict):
            _report_unparseable("list", value, field_name, strict)
            return [value]
        return [str(parsed)]
    if isinstance(value, (list, tuple)):
        return _coerce_list_elements(value, field_name)
    if hasattr(value, "tolist"):  # numpy arrays, pandas Series
        as_list = value.tolist()
        if isinstance(as_list, list):
            return _coerce_list_elements(as_list, field_name)
    _report_unparseable("list", value, field_name, strict)
    return [str(value)]


def _to_dict(value, *, field_name: str | None = None, strict: bool | None = None) -> dict:
    """Coerce a product metadata value to a plain ``dict``.

    ``None`` / NaN / ``pd.NA`` / JSON ``null`` -> ``{}``; a JSON object string -> the parsed dict; anything else ->
    ``{}`` + warning with a per-field counter (``AmazonMetadataParseError`` in strict mode).
    """
    if _is_missing(value):
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            _report_unparseable("object", value, field_name, strict)
            return {}
        if parsed is None:
            return {}
        if isinstance(parsed, dict):
            return parsed
    _report_unparseable("object", value, field_name, strict)
    return {}


def _to_float_or_none(value) -> float | None:
    return None if _is_missing(value) else value


def _to_int_or_none(value) -> int | None:
    return None if _is_missing(value) else int(value)


def product_factory(row: dict) -> AmazonProduct:
    """Construct an AmazonProduct from a dictionary (e.g. a DuckDB row).

    Parameters
    ----------
    row : dict
        Dictionary with product metadata fields.  List/dict fields that
        arrive as ``None`` are replaced with empty containers.  JSON strings
        (DuckDB ``JSON`` columns) and array-like values are parsed into
        plain lists / dicts; NaN / ``pd.NA`` scalars become ``None``.

    Returns
    -------
    AmazonProduct
    """
    return AmazonProduct(
        parent_asin=row["parent_asin"],
        title=_to_str_or_none(row.get("title")),
        main_category=_to_str_or_none(row.get("main_category")),
        average_rating=_to_float_or_none(row.get("average_rating")),
        rating_number=_to_int_or_none(row.get("rating_number")),
        features=_to_list(row.get("features"), field_name="features"),
        description=_to_list(row.get("description"), field_name="description"),
        price=_to_str_or_none(row.get("price")),
        store=_to_str_or_none(row.get("store")),
        categories=_to_list(row.get("categories"), field_name="categories"),
        details=_to_dict(row.get("details"), field_name="details"),
        bought_together=row.get("bought_together"),
    )
