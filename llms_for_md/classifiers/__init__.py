from .base import BaseClassifier, BaseRecommender
from .llm_base import BaseLLMClassifier, LLMClassifier

from .popularity import PopularityClassifier
from .random import RandomClassifier

# Optional classifiers (avoid hard dependency during import)
try:  # Collaborative filtering depends on `implicit`
    from .collaborative_filtering import CollaborativeFilteringClassifier  # type: ignore
except ModuleNotFoundError:
    CollaborativeFilteringClassifier = None  # type: ignore

try:  # Tabular may depend on extra ML libraries
    from .tabular import TabularClassifier  # type: ignore
except ModuleNotFoundError:
    TabularClassifier = None  # type: ignore

try:  # Supervised tabular depends on sklearn
    from .supervised_tabular import SupervisedTabularClassifier  # type: ignore
except ModuleNotFoundError:
    SupervisedTabularClassifier = None  # type: ignore

from .llm import (
    UserItemInteractionLLMClassifier,
    GoodReadsUserItemInteractionLLMClassifier,
    GoodReadsUserProfileLLMGenerator,
    AmazonUserItemInteractionLLMClassifier,
    AmazonUserProfileLLMGenerator,
)

__all__ = [
    "BaseClassifier",
    "BaseRecommender",
    "BaseLLMClassifier",
    "LLMClassifier",
    "PopularityClassifier",
    "RandomClassifier",
    "UserItemInteractionLLMClassifier",
    "GoodReadsUserItemInteractionLLMClassifier",
    "GoodReadsUserProfileLLMGenerator",
    "AmazonUserItemInteractionLLMClassifier",
    "AmazonUserProfileLLMGenerator",
]

# Conditionally expose optional classifiers if available
if CollaborativeFilteringClassifier is not None:  # type: ignore
    __all__.append("CollaborativeFilteringClassifier")
if TabularClassifier is not None:  # type: ignore
    __all__.append("TabularClassifier")
if SupervisedTabularClassifier is not None:  # type: ignore
    __all__.append("SupervisedTabularClassifier")
