"""Abstract base class for user-item interactions across domains."""

import abc
from typing import Any
from datetime import datetime


class BaseInteraction(abc.ABC):
    """Abstract base class for user-item interactions (e.g., reviews, ratings).

    All domain-specific interaction classes should inherit from this class and
    implement the required abstract getter methods.
    """

    @abc.abstractmethod
    def get_interaction_id(self) -> str:
        """Unique identifier for the interaction.

        Returns
        -------
        str
            The unique identifier for this interaction.
        """
        raise NotImplementedError("Subclasses must implement get_interaction_id()")

    @abc.abstractmethod
    def get_user_id(self) -> str:
        """Identifier of the user who created this interaction.

        Returns
        -------
        str
            The user identifier.
        """
        raise NotImplementedError("Subclasses must implement get_user_id()")

    @abc.abstractmethod
    def get_item_id(self) -> str:
        """Identifier of the item this interaction is about.

        Returns
        -------
        str
            The item identifier.
        """
        raise NotImplementedError("Subclasses must implement get_item_id()")

    @property
    def item_id(self) -> str:
        """Unique identifier for the item."""
        return self.get_item_id()

    @abc.abstractmethod
    def get_date_updated(self) -> datetime:
        """Date when this interaction was last updated.

        Returns
        -------
        datetime
            The last update timestamp for this interaction.
        """
        raise NotImplementedError("Subclasses must implement get_date_updated()")

    @abc.abstractmethod
    def get_details(self) -> dict[str, Any]:
        """Get JSON-serializable details for this interaction.

        Returns
        -------
        dict[str, Any]
            Dictionary containing key details about the interaction.
        """
        raise NotImplementedError("Subclasses must implement get_details()")

    @abc.abstractmethod
    def get_rating_value(self) -> float | None:
        """Numeric rating value if available, otherwise None.

        Returns
        -------
        float | None
            Numeric rating associated with this interaction (e.g., 1-5 stars),
            or None if no explicit rating exists.
        """
        raise NotImplementedError("Subclasses must implement get_rating_value()")

    @property
    def is_item_rated(self) -> bool:
        """Whether the interaction contains a positive explicit rating.

        Returns
        -------
        bool
            True if ``rating_value`` is not None and greater than zero.
        """
        value = self.get_rating_value()
        return value is not None and value > 0

    @abc.abstractmethod
    def get_review_text(self) -> str | None:
        """Text content of the interaction.

        Returns
        -------
        str | None
            The text content of the interaction, or None if no text content exists.
        """
        raise NotImplementedError("Subclasses must implement get_review_text()")

    @abc.abstractmethod
    def delete_review_text(self) -> "BaseInteraction":
        """Return a copy of this interaction with any review text removed.

        Returns
        -------
        BaseInteraction
            A copy of this interaction with its textual content cleared if present.
        """
        raise NotImplementedError("Subclasses must implement delete_review_text()")

    @abc.abstractmethod
    def describe(self, **kwargs) -> str:
        """Generate a concise textual summary of the interaction.

        Parameters
        ----------
        **kwargs
            Domain-specific parameters for controlling the description format.

        Returns
        -------
        str
            A textual description of the interaction.
        """
        raise NotImplementedError("Subclasses must implement describe()")
