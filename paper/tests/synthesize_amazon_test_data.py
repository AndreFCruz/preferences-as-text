#!/usr/bin/env python3
"""Write the synthetic Amazon fixture used by the tests (``paper/tests/data/amazon/*.jsonl``).

The two files have the layout of one category of Amazon Reviews 2023 (a reviews file and a ``meta_`` file), so
they can be ingested with ``paper/scripts/tools/ingest_amazon_data.py``. Every value is generated from a fixed seed: no
row comes from the dataset. Each user has at least three reviews with 100 or more characters of text and at least
two short ones, on distinct products, which is what the evaluation split needs.

Usage::

    python paper/tests/synthesize_amazon_test_data.py --output-dir paper/tests/data/amazon
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CATEGORY = "All Beauty"
FILE_STEM = "All_Beauty"
REVIEWS_PER_USER = [5, 5, 5, 5, 5, 6, 6, 6, 6, 7, 9, 10, 12, 12, 21]
MIN_LONG_REVIEWS = 3
MIN_SHORT_REVIEWS = 2
LONG_REVIEW_LEN = 100

ADJECTIVES = ["gentle", "bright", "smooth", "light", "rich", "fresh", "soft", "clear", "warm", "calm", "bold", "fine"]
SCENTS = ["citrus", "lavender", "mint", "vanilla", "rose", "coconut", "almond", "green tea", "sandalwood", "honey"]
PRODUCTS = ["hand cream", "face mask", "nail polish", "hair brush", "lip balm", "body lotion", "shampoo bar",
            "bath salt", "makeup sponge", "eye shadow", "hair clip set", "shaving soap", "foot scrub", "cotton pads"]
BRANDS = ["Northlake", "Vellora", "Quietfield", "Amberline", "Solenne", "Brightwater", "Fernhill", "Oakmere"]
OPENERS = ["I bought this for everyday use", "This was a gift for a friend", "I have tried several of these",
           "After two weeks of use", "I ordered this on a whim", "My third order of this item"]
OPINIONS = ["it works better than I expected", "the quality is fine for the price", "it did not last very long",
            "the scent is pleasant and not too strong", "the packaging arrived in good shape",
            "the colour is a little different from the picture", "it feels comfortable on the skin",
            "I would order it again", "it was smaller than I thought", "it does what the description says"]
SHORT_TEXTS = ["Good.", "Works fine.", "Not for me.", "Nice colour.", "As described.", "Too small.", "Love it.",
               "Would buy again.", "Okay for the price.", "Broke after a week."]
DETAIL_KEYS = ["Brand", "Item Form", "Unit Count", "Scent", "Skin Type", "Package Dimensions", "Material"]


def _long_text(rng: random.Random) -> str:
    sentences = []
    while len(" ".join(sentences)) < LONG_REVIEW_LEN + rng.randint(0, 400):
        sentences.append(f"{rng.choice(OPENERS)} and {rng.choice(OPINIONS)}.")
    return " ".join(sentences)


def _product(rng: random.Random, index: int) -> dict:
    brand = rng.choice(BRANDS)
    scent = rng.choice(SCENTS)
    name = f"{rng.choice(ADJECTIVES).capitalize()} {scent} {rng.choice(PRODUCTS)}"
    details = {"Brand": brand, "Scent": scent.capitalize(), "Unit Count": f"{rng.randint(1, 12)} count"}
    for key in rng.sample(DETAIL_KEYS[3:], k=rng.randint(0, 3)):
        details.setdefault(key, f"{rng.choice(ADJECTIVES).capitalize()} {rng.randint(1, 30)}")
    return {
        "main_category": CATEGORY,
        "title": f"{brand} {name}, pack of {rng.randint(1, 6)} (item {index:03d})",
        "average_rating": round(rng.uniform(2.5, 5.0), 1),
        "rating_number": rng.randint(3, 4000),
        "features": [f"{rng.choice(ADJECTIVES).capitalize()} formula with {rng.choice(SCENTS)}"
                     for _ in range(rng.randint(1, 4))] if rng.random() < 0.3 else [],
        "description": [f"A {rng.choice(ADJECTIVES)} {rng.choice(PRODUCTS)} with {scent}. Made by {brand}."]
        if rng.random() < 0.3 else [],
        "price": round(rng.uniform(3, 60), 2) if rng.random() < 0.25 else None,
        "store": brand if rng.random() < 0.9 else None,
        "categories": [CATEGORY, rng.choice(PRODUCTS).title()] if rng.random() < 0.2 else [],
        "details": details if rng.random() < 0.97 else {},
        "parent_asin": f"TESTITEM{index:04d}",
        "bought_together": None,
    }


def generate(seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Return (reviews, products). One product per review, so no user reviews a product twice."""
    rng = random.Random(seed)
    reviews, products = [], []
    for user_index, n_reviews in enumerate(REVIEWS_PER_USER, start=1):
        n_long = rng.randint(MIN_LONG_REVIEWS, n_reviews - MIN_SHORT_REVIEWS)
        kinds = ["long"] * n_long + ["short"] * (n_reviews - n_long)
        rng.shuffle(kinds)
        for kind in kinds:
            product = _product(rng, len(products) + 1)
            products.append(product)
            rating = float(rng.choice([1, 2, 3, 4, 5, 5, 5]))
            reviews.append({
                "rating": rating,
                "title": rng.choice(SHORT_TEXTS).rstrip("."),
                "text": _long_text(rng) if kind == "long" else rng.choice(SHORT_TEXTS),
                "images": [],
                "asin": product["parent_asin"],
                "parent_asin": product["parent_asin"],
                "user_id": f"TESTUSER{user_index:04d}",
                "timestamp": rng.randint(1_420_070_400_000, 1_672_531_200_000),   # 2015-01-01 .. 2023-01-01, in ms
                "helpful_vote": rng.choice([0, 0, 0, 1, 2, 7]),
                "verified_purchase": True,
            })
    return reviews, products


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    reviews, products = generate(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in ((f"{FILE_STEM}.jsonl", reviews), (f"meta_{FILE_STEM}.jsonl", products)):
        with open(args.output_dir / name, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(f"wrote {len(rows)} rows to {args.output_dir / name}")


if __name__ == "__main__":
    main()
