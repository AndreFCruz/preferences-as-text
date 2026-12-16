"""Generic data classes for multi-domain recommendation systems.

This module provides abstract base classes for users, items, and interactions
that can be subclassed for specific domains (e.g., Goodreads books, Amazon products).
"""

from .db import BaseDB
from .item import BaseItem
from .interaction import BaseInteraction
from .user import BaseUser, UserType

__all__ = [
    "BaseDB",
    "BaseItem",
    "BaseInteraction",
    "BaseUser",
    "UserType",
]
