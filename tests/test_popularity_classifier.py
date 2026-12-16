from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llms_for_md.classifiers.popularity import PopularityClassifier


@dataclass
class DummyItem:
    item_id: str
    details: dict[str, Any] | None = None

    def get_item_id(self) -> str:
        return self.item_id

    def get_details(self) -> dict[str, Any]:
        return self.details or {}

    def describe(self, **kwargs: Any) -> str:
        return f"Item {self.item_id}"


def test_get_item_popularity_oracle_reads_expected_detail_keys() -> None:
    item = DummyItem("book", {"popularity_count": 7, "popularity_average": 4.5})

    count_classifier = PopularityClassifier(popularity_type="count", oracle=True)
    avg_classifier = PopularityClassifier(popularity_type="average", oracle=True)

    assert count_classifier.get_item_popularity(item) == 7
    assert avg_classifier.get_item_popularity(item) == 4.5
