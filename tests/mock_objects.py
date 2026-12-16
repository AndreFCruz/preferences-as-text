"""
Shared test utilities for the llms-for-md package.

This module contains mock implementations and other test utilities that can be
shared across multiple test files.
"""
import time
from typing import Any, Iterator
from unittest.mock import MagicMock

from llms_for_md.eval_data import LLMEvalPoint


class MockResponse:
    """Mock response object that mimics LiteLLM API responses.

    Parameters
    ----------
    content : str
        Content to return in the response
    model : str
        Model name used for the response
    """
    def __init__(self, content="Test response", model="gpt-3.5-turbo"):
        self.choices = [
            MagicMock(
                message=MagicMock(
                    content=content,
                    role="assistant"
                )
            )
        ]
        self.model = model
        self.created = int(time.time())
        self.usage = {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30
        }

    def model_dump(self):
        """
        Returns
        -------
        dict
            Dictionary representation of the response
        """
        return {
            "choices": [{"message": {"content": self.choices[0].message.content, "role": "assistant"}}],
            "model": self.model,
            "created": self.created,
            "usage": self.usage
        }

    def __getitem__(self, key):
        """Make the object subscriptable for accessing attributes with brackets.

        Parameters
        ----------
        key : str
            The key to access

        Returns
        -------
        Any
            The value at the specified key
        """
        return getattr(self, key)


class MockEvalDataPoint(LLMEvalPoint):
    """Mock evaluation data point for testing.

    Parameters
    ----------
    text1 : str
        First text to compare
    text2 : str
        Second text to compare
    """
    def __init__(
        self,
        text1: str,
        text2: str,
        *,
        label: tuple[int, ...] = (1, 0),
    ):
        self.text1 = text1
        self.text2 = text2
        self.label = label

    def get_X(self) -> str:
        """Get the prompt for this evaluation data point."""
        return f"Compare: {self.text1} vs {self.text2}"

    def get_y(self) -> tuple[int, ...]:
        """Get the label for this evaluation data point."""
        return self.label

    @property
    def details(self) -> dict[str, Any]:
        """Get the details of the evaluation data point."""
        return {
            "text1": self.text1,
            "text2": self.text2,
            "label": self.label,
        }

    def iterate_different_orderings(self) -> Iterator[LLMEvalPoint]:
        """Iterate over possible prompt-label pairs of the same evaluation data point."""
        yield self
        yield MockEvalDataPoint(self.text2, self.text1, label=self.label[::-1])
