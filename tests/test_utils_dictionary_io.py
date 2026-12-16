from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from llms_for_md.utils.dictionary import get_params_with_prefix, hash_dict
from llms_for_md.utils.io import from_json, to_json


def test_get_params_with_prefix_supports_multiple_prefix_forms() -> None:
    params = {
        "book_title": "fallback",
        "book_author": "author",
        "booktitle": "ignored",
        "item_title": "primary",
    }

    result = get_params_with_prefix(params, "book")

    assert result["title"] == "ignored"
    assert result["author"] == "author"
    assert "booktitle" not in result


def test_hash_dict_is_deterministic_and_length_sensitive() -> None:
    payload_a = {"b": 2, "a": 1}
    payload_b = {"a": 1, "b": 2}

    digest_a = hash_dict(payload_a, length=8)
    digest_b = hash_dict(payload_b, length=8)

    assert digest_a == digest_b
    assert len(digest_a) == 8


@dataclass
class ExamplePayload:
    name: str
    created_at: datetime


def test_to_and_from_json_round_trip_with_datetime() -> None:
    payload = ExamplePayload(name="sample", created_at=datetime(2024, 1, 2, 3, 4, 5))

    serialized = to_json(payload)
    restored = from_json(ExamplePayload, serialized)

    assert restored == payload
