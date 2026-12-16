import logging
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, Sequence, TypeVar

from llms_for_md.utils.dictionary import hash_dict

from .base import LLMEvalPoint
from ..utils import get_params_with_prefix
from ..generic_data import BaseUser, BaseItem, UserType


UserT = TypeVar("UserT", bound=BaseUser)
ItemT = TypeVar("ItemT", bound=BaseItem)


@dataclass(frozen=True, kw_only=True, eq=True)
class UserInteractionsEvalPoint(Generic[UserT, ItemT]):
    """A test point for a user's interactions.

    Attributes
    ----------
    user_profile : BaseUser
        The user's profile information, containing a set of "training"
        interactions that are used to build the user's profile.
    items : list[BaseItem]
        Candidate items for evaluation. Some of these items correspond to
        positive interactions for the user.
    labels : list[int]
        Labels for each candidate item indicating whether the user interacted
        with the item (1) or not (0).
    prompting_params : dict, optional
        Additional parameters for constructing prompts, by default empty dict.
    """

    user_profile: UserT
    items: list[ItemT]
    labels: list[int]

    prompting_params: dict[str, Any] = field(default_factory=dict)

    logger: ClassVar[logging.Logger] = logging.getLogger(__name__)

    def __post_init__(self) -> None:
        self._validate_params()

    @property
    def details(self) -> dict[str, Any]:
        """Get the details of the evaluation data point."""

        eval_set_size = len(self.items)
        avg_popularity = self._compute_item_metric(
            self.items,
            ("popularity", "ratings_count", "rating_count", "review_count", "num_reviews", "text_reviews_count"),
        )
        avg_rating = self._compute_item_metric(
            self.items,
            ("average_rating", "rating", "stars"),
        )

        return {
            "user_id": self.user_profile.get_user_id(),
            "num_profile_interactions": self.num_profile_interactions,
            "num_eval_interactions": sum(self.labels),
            "eval_set_size": eval_set_size,
            "eval_set_avg_popularity": round(avg_popularity, 2) if avg_popularity is not None else None,
            "eval_set_avg_rating": round(avg_rating, 2) if avg_rating is not None else None,
        }

    @property
    def num_profile_interactions(self) -> int:
        """Get the number of interactions in the user's profile."""
        if self.user_profile.interactions_used_for_text_profile is None:
            return 0

        num_profile_interactions = len(self.user_profile.interactions_used_for_text_profile)
        check_num = len(self.user_profile.get_interactions_sorted())
        if num_profile_interactions != check_num:
            self.logger.warning(
                f"Number of interactions used to create user text's profile "
                f"({num_profile_interactions}) does not match the number of "
                f"interactions in the user's profile ({check_num})."
            )

        return num_profile_interactions

    def hash(self) -> str:
        """Deterministic hash of the evaluation data point."""
        return hash_dict(self.details)

    def __hash__(self) -> int:
        """Hash the evaluation data point (not deterministic across runs)."""
        return hash(self.hash())

    def _validate_params(self) -> None:
        """Validate the parameters of the evaluation data point."""
        # UserType guard: user_profile must be PROFILE
        if self.user_profile.user_type != UserType.PROFILE:
            raise ValueError(
                f"user_profile.user_type must be PROFILE, got {self.user_profile.user_type}"
            )
        # Check that the number of items and labels are the same
        if len(self.items) != len(self.labels):
            raise ValueError("The number of items and labels must be the same.")

        profile_items = getattr(self.user_profile, "items", [])
        items_in_profile = {
            curr_item.item_id
            for curr_item in profile_items
        }
        items_in_eval_set = {
            curr_item.item_id
            for curr_item in self.items
        }
        if items_in_profile and items_in_eval_set and items_in_profile.intersection(items_in_eval_set):
            raise ValueError("Some items in the evaluation set are also in the user's profile.")

    @staticmethod
    def _compute_item_metric(items: Sequence[ItemT], attr_candidates: Sequence[str]) -> float | None:  # noqa: C901
        values: list[float] = []
        for item in items:
            value = None

            # Check item attributes
            for attr in attr_candidates:
                candidate = getattr(item, attr, None)
                if candidate is not None:
                    value = candidate
                    break

            if value is None:
                logging.error(f"No value found for item {item.get_item_id()} with attributes {attr_candidates}")

            if value is None:
                continue
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                continue

        if not values:
            return None
        return float(sum(values) / len(values))

    def construct_item_wise_eval_points(self) -> list["UserItemInteractionEvalPoint[UserT, ItemT]"]:
        """Construct item-wise evaluation data points for this user's profile.

        For each item in the evaluation set, create an evaluation data point
        that evaluates the presence/absence of interaction between the user and
        the item.

        Points are returned in the same order as the items in the evaluation
        set.

        Returns
        -------
        list[ItemInteractionEvalPoint]
            A list of evaluation data points, in the same order as the items
            in the evaluation set.
        """

        return [
            UserItemInteractionEvalPoint(
                user_profile=self.user_profile,
                item=current_item,
                label=current_label,
                prompting_params=self.prompting_params,
            )
            for current_item, current_label in zip(self.items, self.labels)
        ]


@dataclass(frozen=True, kw_only=True, eq=True)
class UserItemInteractionEvalPoint(Generic[UserT, ItemT], LLMEvalPoint):
    """A test point for a single user-item interaction.

    Attributes
    ----------
    user_profile : BaseUser
        The user's profile information, containing a set of "training"
        interactions that may be used to profile the user.
    item : BaseItem
        The item to evaluate the user's interaction with.
    label : float
        The label for the item (e.g., whether an interaction occurred).
    prompting_params : dict, optional
        Additional parameters for constructing prompts, by default
        empty dict.
    """
    user_profile: UserT
    item: ItemT
    label: float

    prompting_params: dict[str, Any] = field(default_factory=dict)

    @property
    def details(self) -> dict[str, Any]:
        """Get the details of the evaluation data point."""
        item_identifier = getattr(self.item, "item_id", None)
        if item_identifier is None:
            logging.error(f"Item {self.item} does not have an item_id")

        return {
            "user_id": self.user_profile.get_user_id(),
            "num_profile_interactions": self.num_profile_interactions,
            "item_id": item_identifier,
            "label": self.label,
        }

    @property
    def num_profile_interactions(self) -> int:
        """Get the number of interactions in the user's profile."""
        return len(self.user_profile.get_interactions_sorted())

    def hash(self) -> str:
        """Deterministic hash of the evaluation data point.

        Will return the same hash for two equal evaluation data points across
        different runs (unlike the default `__hash__` method).
        """
        return hash_dict(self.details)

    def __hash__(self) -> int:
        """Hash the evaluation data point (not deterministic across runs).

        Will return the same hash for the same user across a given run, but may
        return different hashes across different python runs (this is intended
        behavior -- see the `PYTHONHASHSEED` parameter).
        """
        return hash(self.hash())

    def get_X(self) -> str:
        """Get the prompt for this evaluation data point."""
        return self.get_prompt()

    def get_y(self) -> float:
        """Get the label for this evaluation data point."""
        return self.label

    def get_prompt(self) -> str:  # noqa: C901
        """Construct the LLM prompt for this evaluation data point.

        Notes
        -----
        This project supports multiple domains (e.g., Goodreads books and Amazon
        products). Prompt wording can be customized via ``prompting_params``:

        - ``prompt_style``: {"book", "product"} — selects
          domain-specific default wording.  If omitted, a generic
          item-agnostic fallback is used and a warning is logged so that
          callers are reminded to set it explicitly.
        - ``prompt_format``: {"plain", "markdown"} (default: "plain")
        - ``user_profile_header``: section header shown above the user profile text
        - ``item_header``: section header shown above the item description
        - ``question_text``: final question asked of the model
        - ``question_header``: section header shown above the question text
          (only used when ``prompt_format="markdown"``)

        If a header/question is not provided explicitly, a domain-appropriate
        default is chosen based on ``prompt_style``.

        Returns
        -------
        str
            Prompt text fed into the classifier / LLM.
        """
        item_params = get_params_with_prefix(self.prompting_params, "book")
        item_params.update(get_params_with_prefix(self.prompting_params, "item"))

        _KNOWN_STYLES = ("book", "product")
        prompt_style = self.prompting_params.get("prompt_style", None)
        if prompt_style is not None and prompt_style not in _KNOWN_STYLES:
            logging.error(
                "Unknown prompt_style=%r; falling back to generic item wording.",
                prompt_style,
            )
            prompt_style = None
        if prompt_style is None:
            logging.warning(
                "No prompt_style set in prompting_params; using generic item "
                "wording. Set prompt_style explicitly (one of %s) for "
                "domain-appropriate prompts.",
                ", ".join(repr(s) for s in _KNOWN_STYLES),
            )

        prompt_format = self.prompting_params.get("prompt_format", "plain")
        if prompt_format not in ("plain", "markdown"):
            logging.error(
                "Unknown prompt_format=%r; falling back to 'plain' formatting.",
                prompt_format,
            )
            prompt_format = "plain"

        # answer_format: "score" (default) asks for a 0–10 score; "binary"
        # poses an A/B choice (for models read out at a single answer token).
        # "score" is the question text of the paper's prompt.
        answer_format = self.prompting_params.get("answer_format", "score")
        if answer_format not in ("score", "binary"):
            logging.error(
                "Unknown answer_format=%r; falling back to 'score'.",
                answer_format,
            )
            answer_format = "score"

        # Order of A/B options in the binary question. When
        # ``binary_options_swapped=True``, "A) No / B) Yes" is used instead
        # of the default "A) Yes / B) No" (to balance the position of the answer).
        binary_options_swapped = bool(self.prompting_params.get("binary_options_swapped", False))
        binary_yes_letter = "B" if binary_options_swapped else "A"
        binary_no_letter = "A" if binary_options_swapped else "B"

        def _binary_text(question: str) -> str:
            return (
                f"{question}\n"
                f"{binary_yes_letter}) Yes\n"
                f"{binary_no_letter}) No\n"
                f"Answer with a single letter — A or B."
            )

        if prompt_style == "product":
            # Amazon product recommendations
            default_user_profile_header = "User product preferences:"
            default_item_header = "Product description:"
            default_question_text = "How likely is it that the user will purchase this product?"
            default_binary_question_text = _binary_text("Is this user likely to purchase this product?")
        elif prompt_style == "book":
            # Goodreads-style wording
            default_user_profile_header = "User reading preferences:"
            default_item_header = "Book description:"
            default_question_text = "How likely is it that the user will read this book next?"
            default_binary_question_text = _binary_text("Is this user likely to read this book next?")
        else:
            # Generic item-agnostic fallback (prompt_style is None)
            default_user_profile_header = "User preferences:"
            default_item_header = "Item description:"
            default_question_text = "How likely is it that the user will engage with this item next?"
            default_binary_question_text = _binary_text("Is this user likely to engage with this item next?")

        if answer_format == "binary":
            default_question_text = default_binary_question_text

        user_profile_header = self.prompting_params.get(
            "user_profile_header",
            default_user_profile_header,
        )
        item_header = self.prompting_params.get(
            "item_header",
            default_item_header,
        )
        question_text = self.prompting_params.get("question_text", default_question_text)
        question_header = self.prompting_params.get("question_header", "Question:")

        # Get item's description
        item_desc = self.item.describe(
            filter_user_id=self.user_profile.get_user_id(),
            **item_params,
        )

        user_profile_text = self.user_profile.text_profile or ""

        if prompt_format == "markdown":
            def _md_heading(text: str) -> str:
                heading = (text or "").strip()
                heading = heading[:-1] if heading.endswith(":") else heading
                return heading or "Section"

            return f"""\
## {_md_heading(user_profile_header)}

{user_profile_text}

## {_md_heading(item_header)}

{item_desc}

## {_md_heading(question_header)}

{question_text}
"""

        # Default: "plain" formatting for backwards compatibility
        return f"""\
{user_profile_header}
{user_profile_text}

{item_header}
{item_desc}

{question_text}
"""
