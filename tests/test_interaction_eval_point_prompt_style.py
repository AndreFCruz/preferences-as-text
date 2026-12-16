"""Tests for prompt wording in interaction evaluation points."""

from __future__ import annotations

from datetime import datetime

from llms_for_md.eval_data import UserItemInteractionEvalPoint
from llms_for_md.generic_data import BaseItem, BaseUser, UserType


class _DummyUser(BaseUser):
    """Minimal user implementation for prompt tests."""

    def __init__(self, user_id: str, *, text_profile: str | None) -> None:
        super().__init__(text_profile=text_profile, user_type=UserType.PROFILE)
        self._user_id = user_id

    def get_user_id(self) -> str:
        return self._user_id

    def get_interactions_sorted(self) -> list:
        return []

    def get_items(self) -> list:
        return []

    def describe(self, **kwargs) -> str:
        return self.text_profile or ""

    def split_interactions_on_date(self, cutoff_date: datetime) -> tuple[list, list]:
        return [], []


class _DummyItem(BaseItem):
    """Minimal item implementation for prompt tests."""

    def __init__(self, item_id: str) -> None:
        self._item_id = item_id

    def get_item_id(self) -> str:
        return self._item_id

    def get_details(self) -> dict:
        return {"item_id": self._item_id}

    def describe(self, **kwargs) -> str:
        return f"Dummy item description for {self._item_id}"

    def unlink_interactions_from_users(self, users: set[str] | list[str]) -> None:
        return None


def test_get_prompt_defaults_to_generic_item_wording() -> None:
    """When no prompt_style is set, generic item-agnostic wording is used."""
    user = _DummyUser("u1", text_profile="Likes sci-fi and fantasy.")
    item = _DummyItem("i1")
    pt = UserItemInteractionEvalPoint(user_profile=user, item=item, label=1.0)

    prompt = pt.get_prompt()

    assert "User preferences:" in prompt
    assert "Item description:" in prompt
    assert "How likely is it that the user will engage with this item next?" in prompt


def test_get_prompt_uses_product_wording() -> None:
    user = _DummyUser("u1", text_profile="Prefers cooperative board games.")
    item = _DummyItem("i1")
    pt = UserItemInteractionEvalPoint(
        user_profile=user,
        item=item,
        label=1.0,
        prompting_params={"prompt_style": "product"},
    )

    prompt = pt.get_prompt()

    assert "User product preferences:" in prompt
    assert "Product description:" in prompt
    assert "How likely is it that the user will purchase this product?" in prompt


def test_get_prompt_allows_overriding_headers_and_question_text() -> None:
    """Explicit prompt headers/question should override style defaults."""
    user = _DummyUser("u1", text_profile=None)
    item = _DummyItem("i1")
    pt = UserItemInteractionEvalPoint(
        user_profile=user,
        item=item,
        label=1.0,
        prompting_params={
            "prompt_style": "product",
            "user_profile_header": "User profile:",
            "item_header": "Toy description:",
            "question_text": "Would the user like this toy?",
        },
    )

    prompt = pt.get_prompt()

    assert "User profile:" in prompt
    assert "Toy description:" in prompt
    assert "Would the user like this toy?" in prompt

    # Ensure we don't stringify None into the prompt body.
    assert "\nNone\n" not in prompt


def test_get_prompt_markdown_format_adds_headings() -> None:
    """Markdown prompt format should clearly separate sections with headings."""
    user = _DummyUser("u1", text_profile="Enjoys historical fiction.")
    item = _DummyItem("i1")
    pt = UserItemInteractionEvalPoint(
        user_profile=user,
        item=item,
        label=1.0,
        prompting_params={
            "prompt_style": "book",
            "prompt_format": "markdown",
        },
    )

    prompt = pt.get_prompt()

    assert "## User reading preferences" in prompt
    assert "## Book description" in prompt
    assert "## Question" in prompt
    assert "How likely is it that the user will read this book next?" in prompt

