"""Abstract base class for user profiles across domains."""

import abc
from enum import Enum
from datetime import datetime


class UserType(Enum):
    """Enum representing different types of user instances.

    Attributes
    ----------
    FULL : str
        Complete user with all interactions and full functionality.
    PROFILE : str
        User instance containing only profile/training interactions:
        - LLMs: use these interactions to construct a text preference profile for the user;
        - CF: use these interactions to train a model to predict the user's preferences.
    EVAL : str
        User instance containing only evaluation/test interactions: these will
        be used by all models to evaluate how well one can predict the user's
        preferences.
    """
    FULL = "full_user"      # Contains all information about the user
    PROFILE = "profile"     # Contains only profile/training interactions (e.g., reviews)
    EVAL = "eval"           # Contains only evaluation/test interactions (e.g., ratings)


class BaseUser(abc.ABC):
    """Abstract base class for user profiles across domains.

    A user profile aggregates interactions and items, providing methods to
    describe user preferences, split data, and compute statistics.

    This base class also centralizes common user attributes such as
    `text_profile`, `tags`, and `interactions_used_for_text_profile`, so
    subclasses should rely on these properties instead of keeping their own
    copies.
    """

    def __init__(
        self,
        *,
        text_profile: str | None = None,
        interactions_used_for_text_profile: list[str] | None = None,
        tags: list[str] | None = None,
        user_type: "UserType" = None,
    ) -> None:
        """Initialize common user attributes.

        Parameters
        ----------
        text_profile : str, optional
            A textual description of the user's preferences. Defaults to None.
        interactions_used_for_text_profile : list[str], optional
            List of interaction IDs used to generate the text profile.
            Defaults to None.
        tags : list[str], optional
            Tags associated with the user profile. Defaults to None.
        user_type : UserType, optional
            Type of user instance (FULL, PROFILE, or EVAL). If not provided by
            subclasses, defaults to `UserType.FULL`.
        """
        # Defaults: allow external code to set these after construction
        self._text_profile: str | None = text_profile
        self._interactions_used_for_text_profile: list[str] | None = interactions_used_for_text_profile
        self._tags: list[str] | None = tags

        # Store user type if provided; subclasses may set later
        self._user_type: UserType = user_type or UserType.FULL

    @abc.abstractmethod
    def get_user_id(self) -> str:
        """User identifier.

        Returns
        -------
        str
            The unique identifier for this user.
        """
        raise NotImplementedError("Subclasses must implement get_user_id()")

    @abc.abstractmethod
    def get_interactions_sorted(self) -> list:
        """Interactions sorted chronologically (from oldest to newest).

        Returns
        -------
        list
            List of interaction objects sorted by date.
        """
        raise NotImplementedError("Subclasses must implement get_interactions_sorted()")

    @abc.abstractmethod
    def get_items(self) -> list:
        """Items interacted with by the user.

        Returns
        -------
        list
            List of item objects.
        """
        raise NotImplementedError("Subclasses must implement get_items()")

    @property
    def user_type(self) -> UserType:
        """Type of user instance (FULL, PROFILE, or EVAL).

        Returns
        -------
        UserType
            The type of this user instance.
        """
        return self._user_type

    @property
    def text_profile(self) -> str | None:
        """Text profile of the user.

        Returns
        -------
        str or None
            A textual description of the user's preferences.
        """
        return self._text_profile

    @property
    def interactions_used_for_text_profile(self) -> list[str] | None:
        """List of interaction IDs used to generate the text profile.

        Returns
        -------
        list[str] or None
            Interaction IDs contributing to the text profile.
        """
        return self._interactions_used_for_text_profile

    @property
    def tags(self) -> list[str] | None:
        """Tags associated with the user.

        Returns
        -------
        list[str] or None
            List of user tags or attributes.
        """
        return self._tags

    @abc.abstractmethod
    def describe(self, **kwargs) -> str:
        """Generate a description of the user's preferences.

        Parameters
        ----------
        **kwargs
            Domain-specific parameters for controlling the description format.

        Returns
        -------
        str
            A textual description of the user's preferences and history.
        """
        raise NotImplementedError("Subclasses must implement describe()")

    @abc.abstractmethod
    def split_interactions_on_date(
        self,
        cutoff_date: datetime,
    ) -> tuple[list, list]:
        """Split interactions into before and after a cutoff date.

        Parameters
        ----------
        cutoff_date : datetime
            The date to split the interactions on.

        Returns
        -------
        past_interactions, future_interactions : tuple[list, list]
            Two lists of interactions: before and after the cutoff date.
        """
        raise NotImplementedError("Subclasses must implement split_interactions_on_date()")

    def set_text_profile(
        self,
        text_profile: str,
        *,
        interactions_used_for_text_profile: list[str],
        tags: list[str] | None = None,
    ) -> None:
        """Set the text profile of the user.

        Parameters
        ----------
        text_profile : str
            The text profile to set.
        interactions_used_for_text_profile : list[str]
            List of interaction IDs used to generate the text profile.
        tags : list[str], optional
            Tags associated with the user profile.
        """
        self._text_profile = text_profile
        self._interactions_used_for_text_profile = interactions_used_for_text_profile
        self._tags = tags
