from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Iterable

import pytest

from llms_for_md.classifiers.llm import UserProfileLLMGenerator
from llms_for_md.generic_data.interaction import BaseInteraction
from llms_for_md.generic_data.user import BaseUser, UserType


@dataclass
class DummyInteraction(BaseInteraction):

    interaction_id: str
    user_id: str
    _item_id: str
    date_updated: datetime | None = None
    review_text: str | None = None
    rating_value: float | None = None

    def get_interaction_id(self) -> str:
        return self.interaction_id

    def get_user_id(self) -> str:
        return self.user_id

    def get_item_id(self) -> str:
        return self._item_id

    def get_date_updated(self) -> datetime | None:
        return self.date_updated

    def get_details(self) -> dict[str, Any]:
        return {"interaction_id": self.interaction_id}

    def get_rating_value(self) -> float | None:
        return self.rating_value

    def get_review_text(self) -> str | None:
        return self.review_text

    def delete_review_text(self) -> "DummyInteraction":
        return replace(self, review_text=None)

    def describe(self, **kwargs: Any) -> str:
        return f"Interaction {self.interaction_id}"


class DummyUser(BaseUser):

    def __init__(
        self,
        user_id: str,
        interactions: Iterable[DummyInteraction],
        *,
        user_type: UserType = UserType.PROFILE,
        text_profile: str | None = None,
    ) -> None:
        super().__init__(user_type=user_type, text_profile=text_profile)
        self._user_id = user_id
        self._interactions = list(interactions)
        self._items = []

    def get_user_id(self) -> str:
        return self._user_id

    def get_interactions_sorted(self) -> list[DummyInteraction]:
        return list(self._interactions)

    def get_items(self) -> list:
        return self._items

    def describe(self, **kwargs: Any) -> str:
        return f"User {self._user_id} description"

    def split_interactions_on_date(self, cutoff_date: datetime) -> tuple[list, list]:
        before = [i for i in self._interactions if i.date_updated and i.date_updated <= cutoff_date]
        after = [i for i in self._interactions if not i.date_updated or i.date_updated > cutoff_date]
        return before, after


def _build_interaction(idx: int, review_text: str | None = "text") -> DummyInteraction:
    return DummyInteraction(
        interaction_id=f"i{idx}",
        user_id="u",
        _item_id=f"book{idx}",
        date_updated=datetime(2024, 1, idx + 1),
        review_text=review_text,
    )


def test_generate_user_text_profiles_rejects_non_profile_users() -> None:
    generator = UserProfileLLMGenerator(
        "stub-model", system_prompt="Test system prompt", batch_size=1
    )
    eval_user = DummyUser("u1", [_build_interaction(1)], user_type=UserType.EVAL)

    with pytest.raises(ValueError, match="expects PROFILE users"):
        generator.generate_user_text_profiles([eval_user], show_pbar=False)


def test_generate_user_text_profiles_skips_cached_profiles(monkeypatch) -> None:
    generator = UserProfileLLMGenerator(
        "stub-model", system_prompt="Test system prompt", batch_size=10
    )
    cached_user = DummyUser("u1", [_build_interaction(1)], text_profile="cached profile")
    missing_user = DummyUser("u2", [_build_interaction(2)])

    call_count = {"value": 0}

    def fake_complete(prompts, *, max_retries_invalid_answers=1):
        call_count["value"] += 1
        assert len(prompts) == 1
        return [("mystery, thriller", "generated profile text")]

    monkeypatch.setattr(generator, "complete_prompt_responses", fake_complete)

    updated = generator.generate_user_text_profiles(
        [cached_user, missing_user],
        show_pbar=False,
    )

    assert call_count["value"] == 1
    assert cached_user.text_profile == "cached profile"
    assert missing_user.text_profile == "generated profile text"
    assert missing_user.tags == ["mystery", "thriller"]
    assert len(updated) == 2


def test_select_interaction_ids_allows_non_text_reviews() -> None:
    generator = UserProfileLLMGenerator("stub-model", system_prompt="Test system prompt")
    user = DummyUser("u1", [_build_interaction(1, None), _build_interaction(2, "review")])

    ids = generator._select_interaction_ids(
        user,
        use_only_text_reviews=False,
        min_review_length=999,
    )

    assert ids == ["i1", "i2"]


def test_select_interaction_ids_respects_min_length() -> None:
    generator = UserProfileLLMGenerator("stub-model", system_prompt="Test system prompt")
    user = DummyUser(
        "u1",
        [
            _build_interaction(1, "short"),
            _build_interaction(2, "long enough review"),
            _build_interaction(3, None),
        ],
    )

    ids = generator._select_interaction_ids(
        user,
        use_only_text_reviews=True,
        min_review_length=10,
    )

    assert ids == ["i2"]
