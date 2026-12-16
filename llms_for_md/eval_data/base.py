"""Generic meta class for evaluation data points."""
import abc
import logging
from typing import Iterator, Any


class EvalPoint(abc.ABC):
    """An abstract base class for evaluation data points."""

    @property
    @abc.abstractmethod
    def details(self) -> dict[str, Any]:
        """Get the details of the evaluation data point."""
        raise NotImplementedError("Subclasses must implement details property")

    @abc.abstractmethod
    def get_X(self) -> str:
        """Get the prompt for this evaluation data point."""
        raise NotImplementedError("Subclasses must implement get_X()")

    @abc.abstractmethod
    def get_y(self) -> tuple[int, ...]:
        """Get the label for this evaluation data point."""
        raise NotImplementedError("Subclasses must implement get_y()")

    def get_X_y(self) -> tuple[str, tuple[int, ...]]:
        """Get the prompt and label for this evaluation data point."""
        return self.get_X(), self.get_y()


class LLMEvalPoint(EvalPoint):
    """A concrete base class for LLM evaluation data points."""

    def __init__(self):
        super().__init__()
        self._logger = logging.getLogger(__name__)

    def iterate_different_orderings(self) -> Iterator["LLMEvalPoint"]:
        """Iterate over possible prompt-label pairs of the same evaluation data point.

        Notes
        -----
        Subclasses should override this method to yield all possible orderings
        of the two options in order to correct for prompt order bias ("A-bias").
        """
        yield self
