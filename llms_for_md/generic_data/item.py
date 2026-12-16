"""Abstract base class for items across domains."""
import abc
from typing import Any


class BaseItem(abc.ABC):
    """Abstract base class for items such as books and products.

    All domain-specific item classes should inherit from this class and
    implement the required abstract methods and properties.
    """

    @abc.abstractmethod
    def get_item_id(self) -> str:
        """Unique identifier for the item.

        Returns
        -------
        str
            The unique identifier for this item.
        """
        raise NotImplementedError("Subclasses must implement get_item_id()")

    @property
    def item_id(self) -> str:
        """Unique identifier for the item."""
        return self.get_item_id()

    @abc.abstractmethod
    def get_details(self) -> dict[str, Any]:
        """Get JSON-serializable details for this item.

        Returns
        -------
        dict[str, Any]
            Dictionary containing key details about the item.
        """
        raise NotImplementedError("Subclasses must implement get_details()")

    @abc.abstractmethod
    def describe(self, **kwargs) -> str:
        """Generate a textual description of the item.

        Parameters
        ----------
        **kwargs
            Domain-specific parameters for controlling the description format.

        Returns
        -------
        str
            A textual description of the item suitable for LLM prompts or
            human consumption.
        """
        raise NotImplementedError("Subclasses must implement describe()")

    @abc.abstractmethod
    def unlink_interactions_from_users(self, users: set[str] | list[str]) -> None:
        """Unlink interactions from users.

        Parameters
        ----------
        users : set[str] | list[str]
            User IDs to unlink interactions from (evaluation users).
        """
        raise NotImplementedError("Subclasses must implement unlink_interactions_from_users()")
