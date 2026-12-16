"""Integrity checks for Amazon product metadata.

The DuckDB ``JSON`` columns ``categories``, ``features`` and ``description`` must reach ``AmazonProduct`` as lists
of strings. A list of single characters (``list(json_string)``) means the column was not parsed. This module

- detects such products (:func:`is_char_split_list`, :func:`is_char_split_product`), and
- guards every place that loads Amazon products: :func:`check_products` for database loads and
  :func:`check_eval_points` for eval points and training pairs read from pickles. Both raise
  :class:`MalformedAmazonMetadataError`.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Iterator

__all__ = [
    "AMAZON_PRODUCT_PARSER_VERSION",
    "LIST_FIELDS",
    "MalformedAmazonMetadataError",
    "is_char_split_list",
    "char_split_fields",
    "is_char_split_product",
    "is_amazon_product",
    "iter_products",
    "check_products",
    "check_eval_points",
]

logger = logging.getLogger(__name__)

#: Version of the DB -> ``AmazonProduct`` parser, recorded in the metadata of saved eval points and training pairs.
AMAZON_PRODUCT_PARSER_VERSION = 3

#: The list-typed metadata fields.
LIST_FIELDS = ("categories", "features", "description")

_AMAZON_SCHEMA_MODULE = "llms_for_md.amazon_data.schema"


class MalformedAmazonMetadataError(RuntimeError):
    """Amazon products whose metadata lists are split into single characters."""


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def is_char_split_list(value: Any) -> bool:
    """Whether ``value`` looks like ``list(json_string)``: a list of single-character strings.

    True for a list of at least 2 one-character strings that either starts with ``'['`` and ends with ``']'``
    (the split of a JSON array, including the empty one ``['[', ']']``) or has at least 8 elements.
    """
    if not isinstance(value, list) or len(value) < 2:
        return False
    if not all(isinstance(elem, str) and len(elem) == 1 for elem in value):
        return False
    return (value[0] == "[" and value[-1] == "]") or len(value) >= 8


def char_split_fields(product: Any) -> list[str]:
    """Names of the list fields of ``product`` that are char-split."""
    return [name for name in LIST_FIELDS if is_char_split_list(getattr(product, name, None))]


def is_char_split_product(product: Any) -> bool:
    """Whether any list field of ``product`` is char-split."""
    return any(is_char_split_list(getattr(product, name, None)) for name in LIST_FIELDS)


def is_amazon_product(obj: Any) -> bool:
    """Duck-typed ``isinstance(obj, AmazonProduct)`` that also holds for objects restored from old pickles."""
    cls = type(obj)
    return cls.__name__ == "AmazonProduct" and cls.__module__ == _AMAZON_SCHEMA_MODULE


def iter_products(eval_points: Iterable[Any]) -> Iterator[Any]:
    """Distinct ``AmazonProduct`` objects (by ``id()``) held by eval points.

    Covers each point's candidate ``items`` and the products of its ``user_profile`` (the profile history rendered
    in profile-generation prompts). Objects that are not Amazon products are skipped, so the generator is empty
    for eval points of other datasets.
    """
    seen: set[int] = set()
    for point in eval_points:
        # Duck-typed and defensive: anything that is not shaped like an eval point (e.g. a dict, whose ``items``
        # attribute is a method) simply contributes no products.
        items = getattr(point, "items", None)
        candidates = list(items) if isinstance(items, (list, tuple)) else []
        single = getattr(point, "item", None)
        if single is not None:
            candidates.append(single)
        user = getattr(point, "user_profile", None)
        products_map = getattr(user, "_products_map", None)
        if isinstance(products_map, dict):
            candidates.extend(products_map.values())
        for obj in candidates:
            if id(obj) in seen or not is_amazon_product(obj):
                continue
            seen.add(id(obj))
            yield obj


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def _count_char_split(products: Iterable[Any]) -> tuple[int, int, dict[str, int], list[str]]:
    n_total = n_char_split = 0
    per_field = {name: 0 for name in LIST_FIELDS}
    examples: list[str] = []
    for product in products:
        n_total += 1
        fields = char_split_fields(product)
        if not fields:
            continue
        n_char_split += 1
        for name in fields:
            per_field[name] += 1
        if len(examples) < 3:
            examples.append(str(getattr(product, "parent_asin", "?")))
    return n_total, n_char_split, per_field, examples


def check_products(products: Iterable[Any], source: Any = None) -> int:
    """Raise if any product loaded from the database is char-split; return the number of products checked."""
    n_total, n_char_split, per_field, examples = _count_char_split(products)
    if n_char_split:
        raise MalformedAmazonMetadataError(
            f"{n_char_split:,} of {n_total:,} Amazon products loaded from {source or 'the database'} have "
            f"char-split metadata lists ({per_field}; e.g. {examples}). The JSON columns were not parsed; check "
            "the column types of the database and the DB -> AmazonProduct parser."
        )
    return n_total


def check_eval_points(points: Iterable[Any], source: Any = None) -> dict[str, Any]:
    """Guard for unpickled eval points and training pairs.

    A no-op for points without Amazon products. Raises :class:`MalformedAmazonMetadataError` if any Amazon product
    is char-split. Returns ``{"n_products", "n_char_split", "per_field"}``.
    """
    n_total, n_char_split, per_field, examples = _count_char_split(iter_products(points))
    if n_char_split:
        raise MalformedAmazonMetadataError(
            f"{n_char_split:,} of {n_total:,} Amazon products in {source or 'the loaded eval points'} have "
            f"char-split metadata lists ({per_field}; e.g. {examples}). Regenerate the file from the database."
        )
    if n_total:
        logger.info("Amazon metadata check passed for %s: %d products, none char-split", source, n_total)
    return {"n_products": n_total, "n_char_split": n_char_split, "per_field": per_field}
