"""
LLM classifier base classes.

- ``BaseLLMClassifier``: abstract base holding prompt formatting, batching, and
  score extraction. Subclasses implement ``complete_prompt_responses()``.
- ``LLMClassifier``: concrete implementation that queries an LLM through an API client.
"""
import abc
import os
import re
import math
import logging
import functools
from typing import Any
from collections.abc import Collection

import numpy as np
from tqdm import tqdm

# Dependency import delayed to ease test mocking
try:
    from llm_api_client import APIClient  # type: ignore
except ModuleNotFoundError:
    APIClient = None  # type: ignore

from .base import BaseClassifier
from ..eval_data import LLMEvalPoint
from ..llm_providers import get_provider_call_kwargs, to_litellm_model_name


def score_to_proba(
    answer: str | None,
    *,
    max_score: int = 10,
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Convert a numeric LLM score answer to a 2-class probability vector.

    Maps ``answer`` (a string of an integer or float in ``[0, max_score]``) to
    ``[1 - p, p]`` where ``p = score / max_score``. On parse failure or a
    non-finite score, returns the neutral probability ``[0.5, 0.5]``. Out-of-
    range scores are clamped to ``[0, 1]`` after normalization.

    Used by the score classifier (``UserItemInteractionLLMClassifier``).
    """
    try:
        if answer is None or answer == "":
            raise ValueError("Answer is None or empty")
        score = float(answer) / max_score
        if not np.isfinite(score):
            raise ValueError("Non-finite score")
        score = min(max(score, 0.0), 1.0)
        return np.array([1 - score, score], dtype=np.float32)
    except Exception:
        if logger is not None:
            logger.error("Invalid numeric answer from LLM: %s; using neutral score", answer)
        return np.array([0.5, 0.5], dtype=np.float32)


class BaseLLMClassifier(BaseClassifier, abc.ABC):
    """Abstract base for LLM-backed classifiers.

    Encapsulates the parts that do not depend on *how* completions are obtained:
    - prompt formatting per eval point (via the eval point's own interface)
    - batching over the eval set
    - order-bias correction (swap A/B, average scores)
    - parsing an answer string into class probabilities

    Subclasses must implement ``complete_prompt_responses`` to produce
    ``(answer, chain_of_thought)`` tuples for a batch of user prompts.
    """

    def __init__(
        self,
        model_name: str,
        answer_regex: str,
        system_prompt: str,
        correct_order_bias: bool = True,
        batch_size: int = 500,
        seed: int = 42,
        **inference_kwargs,
    ):
        self.model_name = model_name
        self.answer_regex = answer_regex
        self.system_prompt = system_prompt
        self.correct_order_bias = correct_order_bias
        self.batch_size = batch_size
        self.seed = seed
        self.inference_kwargs = inference_kwargs

        # Default inference kwargs
        self.inference_kwargs.setdefault("temperature", 1.0)
        self.inference_kwargs.setdefault("seed", self.seed)

        # `reasoning_effort` (low / medium / high) for reasoning models. LiteLLM only forwards it for
        # models in its registry; newer gateway models (gpt-6 family) are unknown to LiteLLM 1.80, which
        # would then reject the parameter as unsupported. Allow it explicitly instead of dropping it.
        if "reasoning_effort" in self.inference_kwargs:
            allowed = list(self.inference_kwargs.get("allowed_openai_params") or [])
            if "reasoning_effort" not in allowed:
                allowed.append("reasoning_effort")
            self.inference_kwargs["allowed_openai_params"] = allowed

        # Create a logger instance
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    def fit(self, samples: Collection) -> None:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support fitting via the BaseClassifier interface"
        )

    @property
    def details(self) -> dict[str, Any]:
        """Common details dict for LLM classifiers. Subclasses should override
        and merge additional fields (e.g., ``max_api_rpm`` for API clients)."""
        return {
            "class_name": self.__class__.__name__,
            "model_name": self.model_name,
            "answer_regex": self.answer_regex,
            "system_prompt": self.system_prompt,
            "correct_order_bias": self.correct_order_bias,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "inference_kwargs": self.inference_kwargs,
        }

    @abc.abstractmethod
    def complete_prompt_responses(
        self,
        user_prompts: list[str] | str,
        max_retries_invalid_answers: int = 1,
    ) -> list[tuple[str | None, str | None]]:
        """Return ``(answer, chain_of_thought)`` tuples for each prompt.

        Implementations may parse the answer out of a longer completion
        (``LLMClassifier``) or produce the answer directly.
        A tuple of ``(None, None)`` signals a hard failure for that prompt;
        callers treat that as an ambivalent / neutral score.
        """
        raise NotImplementedError

    def _get_score_from_text_answer(self, answer: str) -> np.ndarray:
        """Map an LLM multiple-choice text answer to class probabilities.

        Default mapping treats "A" / "B" as the two binary options and "C"
        (or any unknown answer) as a neutral (0.5, 0.5). Subclasses with a
        different answer format (e.g., a 0–10 score) should override.
        """
        answer_to_confidence_scores = {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([0.0, 1.0], dtype=np.float32),
            "C": np.array([0.5, 0.5], dtype=np.float32),
        }
        return answer_to_confidence_scores.get(answer, np.array([0.5, 0.5], dtype=np.float32))

    def _predict_proba_batch(
        self,
        batch_samples: Collection[LLMEvalPoint],
    ) -> np.ndarray:
        """Predict class probabilities for a batch of eval points.

        Performs order-bias correction when ``self.correct_order_bias`` is
        True (averaging the original and A/B-swapped scores).
        """
        prompts_og: list[str] = []      # Prompts with original ordering
        prompts_rev: list[str] = []     # Prompts with reversed ordering

        for sample in batch_samples:
            X_og = sample.get_X()
            prompts_og.append(X_og)

            if self.correct_order_bias:
                _sample_og, *other_sample_orderings = list(sample.iterate_different_orderings())
                if len(other_sample_orderings) == 0:
                    continue
                elif len(other_sample_orderings) == 1:
                    X_rev = other_sample_orderings[0].get_X()
                    prompts_rev.append(X_rev)
                else:
                    raise NotImplementedError(
                        f"Expected 0 or 1 alternative orderings, got "
                        f"{len(other_sample_orderings)}")

        # Generate responses via the subclass-specific completion backend
        responses_og = self.complete_prompt_responses(prompts_og)
        responses_rev = self.complete_prompt_responses(prompts_rev) if prompts_rev else []

        scores_og = np.vstack([self._get_score_from_text_answer(answer) for answer, _cot in responses_og])

        if self.correct_order_bias and responses_rev:
            scores_rev = np.vstack([self._get_score_from_text_answer(answer) for answer, _cot in responses_rev])
            # Reverse each score in scores_rev (swap positions) to match true probabilities
            scores_rev = scores_rev[:, [1, 0]]
            scores = (scores_og + scores_rev) / 2.0
        else:
            scores = scores_og

        return scores

    def predict_proba(
        self,
        samples: Collection[LLMEvalPoint],
        *,
        show_pbar: bool = True,
    ) -> np.ndarray:
        """Predict scores for each sample, in batches of ``self.batch_size``."""
        if not isinstance(samples, Collection):
            raise ValueError("samples must be a collection")
        if not all(isinstance(sample, LLMEvalPoint) for sample in samples):
            raise ValueError("all samples must be instances of LLMEvalPoint")

        n_samples = len(samples)
        n_batches = math.ceil(n_samples / self.batch_size)
        predictions_per_batch: list[np.ndarray] = []

        pbar = tqdm(desc="Running LLM classifier", total=n_samples, disable=not show_pbar)

        for batch_idx in range(n_batches):
            batch_samples = samples[
                batch_idx * self.batch_size:
                (batch_idx + 1) * self.batch_size
            ]

            batch_preds = self._predict_proba_batch(batch_samples)
            predictions_per_batch.append(batch_preds)
            pbar.update(len(batch_samples))

        return np.concatenate(predictions_per_batch, axis=0)


class LLMClassifier(BaseLLMClassifier):
    """API-backed LLM classifier.

    Sends chat-completion requests through ``llm_api_client.APIClient``.

    Make sure the given prompt correctly instructs LLM's answer format!
    """

    def __init__(
        self,
        model_name: str,
        answer_regex: str,
        system_prompt: str,
        correct_order_bias: bool = True,
        max_api_rpm: int = 5_000,
        max_api_tpm: int = 2_000_000,
        batch_size: int = 500,
        seed: int = 42,
        **inference_kwargs,
    ):
        super().__init__(
            model_name=model_name,
            answer_regex=answer_regex,
            system_prompt=system_prompt,
            correct_order_bias=correct_order_bias,
            batch_size=batch_size,
            seed=seed,
            **inference_kwargs,
        )
        self.max_api_rpm = max_api_rpm
        self.max_api_tpm = max_api_tpm

        # Defer API client creation until first use so tests can import without the dependency
        self._api_client = None

        # Check OpenAI API key
        if "openai" in self.model_name.lower() and "OPENAI_API_KEY" not in os.environ:
            self._logger.warning("OpenAI API key not found in environment variables")

    @property
    def history(self) -> list[dict[str, str]]:
        """Get the history of prompts, completions, and answers, respectively."""
        api_client = self.get_api_client()
        return api_client.history

    @property
    def details(self) -> dict[str, Any]:
        return {
            **super().details,
            "max_api_rpm": self.max_api_rpm,
        }

    def _parse_response(self, response: dict) -> tuple[str | None, str | None]:
        """Parse the answer from the LLM response, and split it into CoT and answer.

        Parameters
        ----------
        response : dict
            The API response as a dictionary.

        Returns
        -------
        answer, chain_of_thought : tuple[str | None, str | None]
            The final answer from the LLM, following the self.answer_format
            regex, and the Chain-of-Thought reasoning from the LLM.
            Returns (None, None) if the response cannot be parsed.
        """
        # Safely extract the assistant message content. In some edge-cases (e.g., rate-limit
        # errors, content-filter blocks, or other transient API failures) the structure of the
        # response may differ from the standard schema or the `content` field can be `None`.
        try:
            full_str = response.choices[0].message.content  # type: ignore[attr-defined]
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            # Malformed response - treat as failure so that caller can retry.
            self._logger.error(
                "Malformed API response - could not extract content: %s. Error: %s",
                response,
                exc,
            )
            return None, None

        # Guard against `None` payloads (e.g., when content filtering removes the message).
        if full_str is None or len(full_str) == 0:
            self._logger.error("Empty `content` field in API response - treating as invalid answer: %s", response)
            return None, None

        # Attempt to parse the answer using the provided regex.
        match = re.search(self.answer_regex, full_str)
        if match is None:
            self._logger.error(
                "Could not find answer matching regex '%s' in response: %s", self.answer_regex, full_str
            )
            return None, full_str

        answer = match.group(1)
        return answer, full_str

    def get_api_client(self) -> APIClient:
        """Initialize the API client if not yet created."""
        if self._api_client is not None:
            return self._api_client

        api_client_cls = APIClient
        if api_client_cls is None:  # Attempt a late import if not patched
            try:
                from llm_api_client import APIClient as _RealAPIClient  # type: ignore
                api_client_cls = _RealAPIClient  # type: ignore
            except ModuleNotFoundError as exc:  # pragma: no cover
                raise ModuleNotFoundError(
                    "llm_api_client is not installed. For tests, patch "
                    "llms_for_md.classifiers.llm_base.APIClient; otherwise install the dependency."
                ) from exc

        # Resolve provider connection kwargs (e.g., a Bifrost gateway client) first, so
        # a failure here never leaves an unbound client cached
        provider_call_kwargs = get_provider_call_kwargs(self.model_name)

        api_client = api_client_cls(
            max_requests_per_minute=self.max_api_rpm,
            max_tokens_per_minute=self.max_api_tpm,
            max_workers=min(self.batch_size, self.max_api_rpm),
            max_delay_seconds=10 * 60,
        )

        # Bind them to the API call itself, so credentials never enter the request
        # history or LiteLLM's logs of call kwargs
        if provider_call_kwargs:
            api_client.api_call = functools.partial(api_client.api_call, **provider_call_kwargs)

        self._api_client = api_client
        return self._api_client

    def complete_prompt_responses(
        self,
        user_prompts: list[str] | str,
        max_retries_invalid_answers: int = 1,
    ) -> list[tuple[str | None, str | None]]:
        """Generate a response from the LLM, and extract a correctly formatted answer.

        Parameters
        ----------
        user_prompts : list[str] | str
            The prompt(s) to complete.
        max_retries_invalid_answers : int, optional
            Maximum number of retries for requests that don't return a valid answer.

        Returns
        -------
        completion_responses : list[tuple[str | None, str | None]]
            The LLM's completion response to each prompt, each response is
            composed of a tuple of `(answer, cot)`:
            - `answer` is the answer parsed from the LLM completion response.
              Can be None for failed API requests or non-conforming API responses.
            - `cot` is the chain of thought reasoning.
              Can be None for failed API requests.
        """
        # Validate input parameters
        if isinstance(user_prompts, str):
            user_prompts = [user_prompts]
        elif len(user_prompts) == 0:
            return []

        # **Break case**: max_retries is less than 0
        if max_retries_invalid_answers < 0:
            self._logger.critical(f"Reached max_retries for {len(user_prompts)} prompts, returning empty answers")
            return [(None, None) for _ in range(len(user_prompts))]

        # **Base case**: submit API requests
        requests: list[dict] = [
            dict(
                model=to_litellm_model_name(self.model_name),
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                **self.inference_kwargs,
            )
            for prompt in user_prompts
        ]

        # 1. Make the API requests -- This will block until all requests are completed!
        api_client = self.get_api_client()
        responses = api_client.make_requests_with_retries(
            requests=requests,
            sanitize=True,
            timeout=5 * 60,    # timeout after 5 mins waiting for all requests to complete
            max_retries=3,
        )

        # 2. Extract the answers
        parsed_responses = [self._parse_response(response) for response in responses]

        # 3. Check if any requests failed
        failed_requests_idx = [i for i, (answer, _cot) in enumerate(parsed_responses) if answer is None]

        # **Recursion case**: recursive call to complete_prompt_responses for failed requests
        if len(failed_requests_idx) > 0:
            failed_prompts = [user_prompts[i] for i in failed_requests_idx]

            self._logger.error(
                f"Failed to complete {len(failed_prompts)} completion requests, "
                f"retrying with {max_retries_invalid_answers - 1} retries remaining... "
                f"(recursive call)")

            responses_after_retries = self.complete_prompt_responses(
                failed_prompts,
                max_retries_invalid_answers=max_retries_invalid_answers - 1,
            )
            for i, (answer, cot) in enumerate(responses_after_retries):
                if answer is not None:
                    parsed_responses[failed_requests_idx[i]] = (answer, cot)

        return parsed_responses
