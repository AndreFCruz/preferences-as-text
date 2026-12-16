"""Amazon Reviews 2023 dataset loading and schema utilities."""

from .schema import AmazonProduct, AmazonReview, product_factory, review_factory
from .user import AmazonUser
from .db import AmazonDB
from .loader import load_products, load_reviews

__all__ = [
    # Schema classes
    "AmazonProduct",
    "AmazonReview",
    "AmazonUser",
    "AmazonDB",
    # Factory functions
    "product_factory",
    "review_factory",
    # Loader functions
    "load_products",
    "load_reviews",
]
