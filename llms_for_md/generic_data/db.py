"""Abstract base class for domain-specific databases."""

from __future__ import annotations

import abc
import logging
from typing import Any, Generic, TypeVar

from ..utils import hash_dict
from .interaction import BaseInteraction
from .item import BaseItem
from .user import BaseUser

ItemT = TypeVar("ItemT", bound=BaseItem)
UserT = TypeVar("UserT", bound=BaseUser)
InteractionT = TypeVar("InteractionT", bound=BaseInteraction)


class BaseDB(Generic[UserT, ItemT, InteractionT], metaclass=abc.ABCMeta):
    """Generic interface for lazily loaded domain databases.

    Subclasses are expected to implement the data loading hooks for items,
    interactions, and users. The :meth:`initialize` method orchestrates the
    loading process and stores the resulting maps for convenient access.

    Parameters
    ----------
    logger : logging.Logger, optional
        Logger instance to use for status messages. If ``None`` (default), a
        logger is created with the class name.
    """

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger(self.__class__.__name__)
        self._items_map: dict[str, ItemT] | None = None
        self._users_map: dict[str, UserT] | None = None
        self._interactions_map: dict[str, InteractionT] | None = None

    def initialize(self, **loader_kwargs) -> None:
        """Load domain data and populate internal caches.

        Parameters
        ----------
        **loader_kwargs
            Keyword arguments forwarded to the concrete loader hooks.

        Raises
        ------
        RuntimeError
            If any of the loader hooks return ``None``.
        """

        self._logger.info("Initializing %s", self.__class__.__name__)

        interactions = self.load_interactions(**loader_kwargs)
        items = self.load_items(**loader_kwargs)
        users = self.load_users(
            interactions=interactions,
            items=items,
            **loader_kwargs,
        )

        self.populate_relationships(
            users=users,
            items=items,
            interactions=interactions,
            **loader_kwargs,
        )

        if interactions is None or items is None or users is None:
            raise RuntimeError(
                "Loader hooks must not return None. ``load_*`` methods should "
                "return populated dictionaries."
            )

        self._interactions_map = interactions
        self._items_map = items
        self._users_map = users

        self._logger.info("Initialization complete")

    @abc.abstractmethod
    def load_items(self, **loader_kwargs) -> dict[str, ItemT]:
        """Load domain items.

        Parameters
        ----------
        **loader_kwargs
            Keyword arguments used by the concrete implementation.

        Returns
        -------
        dict[str, ItemT]
            Mapping from item identifier to domain-specific item objects.
        """
        pass

    @abc.abstractmethod
    def load_interactions(self, **loader_kwargs) -> dict[str, InteractionT]:
        """Load domain user-item interactions.

        Parameters
        ----------
        **loader_kwargs
            Keyword arguments used by the concrete implementation.

        Returns
        -------
        dict[str, InteractionT]
            Mapping from interaction identifier to domain-specific interaction
            objects.
        """
        pass

    @abc.abstractmethod
    def load_users(
        self,
        *,
        interactions: dict[str, InteractionT],
        items: dict[str, ItemT],
        **loader_kwargs,
    ) -> dict[str, UserT]:
        """Construct user objects for the domain.

        Parameters
        ----------
        interactions : dict[str, InteractionT]
            Already loaded interactions.
        items : dict[str, ItemT]
            Already loaded items.
        **loader_kwargs
            Keyword arguments used by the concrete implementation.

        Returns
        -------
        dict[str, UserT]
            Mapping from user identifier to domain-specific user objects.
        """
        pass

    @abc.abstractmethod
    def populate_relationships(
        self,
        *,
        users: dict[str, UserT],
        items: dict[str, ItemT],
        interactions: dict[str, InteractionT],
        **loader_kwargs,
    ) -> None:
        """Hook for establishing cross-object references.

        Parameters
        ----------
        users : dict[str, UserT]
            Loaded user objects.
        items : dict[str, ItemT]
            Loaded item objects.
        interactions : dict[str, InteractionT]
            Loaded interaction objects.
        **loader_kwargs
            Keyword arguments used by the concrete implementation.
        """

    @property
    def items(self) -> list[ItemT]:
        """Domain items.

        Returns
        -------
        list[ItemT]
            Item instances collected during initialization.

        Raises
        ------
        RuntimeError
            If :meth:`initialize` has not been called.
        """

        self._ensure_initialized("items property")
        assert self._items_map is not None  # for mypy
        return list(self._items_map.values())

    @property
    def items_map(self) -> dict[str, ItemT]:
        """Mapping from item identifier to item instance."""

        self._ensure_initialized("items_map property")
        assert self._items_map is not None
        return self._items_map

    @property
    def interactions(self) -> list[InteractionT]:
        """Domain interactions.

        Returns
        -------
        list[InteractionT]
            Interaction instances collected during initialization.

        Raises
        ------
        RuntimeError
            If :meth:`initialize` has not been called.
        """

        self._ensure_initialized("interactions property")
        assert self._interactions_map is not None
        return list(self._interactions_map.values())

    @property
    def interactions_map(self) -> dict[str, InteractionT]:
        """Mapping from interaction identifier to interaction instance."""

        self._ensure_initialized("interactions_map property")
        assert self._interactions_map is not None
        return self._interactions_map

    @property
    def users(self) -> list[UserT]:
        """Domain users.

        Returns
        -------
        list[UserT]
            User instances collected during initialization.

        Raises
        ------
        RuntimeError
            If :meth:`initialize` has not been called.
        """

        self._ensure_initialized("users property")
        assert self._users_map is not None
        return list(self._users_map.values())

    @property
    def users_map(self) -> dict[str, UserT]:
        """Mapping from user identifier to user instance."""

        self._ensure_initialized("users_map property")
        assert self._users_map is not None
        return self._users_map

    @property
    def is_initialized(self) -> bool:
        """Whether initialization has been completed."""

        return (
            self._items_map is not None
            and self._users_map is not None
            and self._interactions_map is not None
        )

    @property
    def details(self) -> dict[str, Any]:
        """Summary metadata for the loaded dataset.

        Returns
        -------
        dict[str, Any]
            Dataset metadata including counts and content hashes for items,
            users, and interactions. The content hashes are computed from
            sorted ID lists to ensure deterministic identification of the
            exact dataset contents.
        """

        self._ensure_initialized("details property")
        return {
            "class": self.__class__.__name__,
            "n_items": len(self.items_map),
            "n_users": len(self.users_map),
            "n_interactions": len(self.interactions_map),
            "user_ids_hash": hash_dict({"ids": sorted(self.users_map.keys())}),
            "item_ids_hash": hash_dict({"ids": sorted(self.items_map.keys())}),
            "interaction_ids_hash": hash_dict({"ids": sorted(self.interactions_map.keys())}),
        }

    def hash(self) -> str:
        """Compute a stable hash representing the dataset state.

        Returns
        -------
        str
            Hash derived from :attr:`details`.
        """

        return hash_dict(self.details)

    def _ensure_initialized(self, method_name: str) -> None:
        """Guard access to properties that require initialization.

        Parameters
        ----------
        method_name : str
            Name of the calling context for error reporting.

        Raises
        ------
        RuntimeError
            If :meth:`initialize` has not been called yet.
        """

        if not self.is_initialized:
            raise RuntimeError(
                f"Cannot execute '{method_name}'. Database not initialized. "
                "Call `initialize` first."
            )
