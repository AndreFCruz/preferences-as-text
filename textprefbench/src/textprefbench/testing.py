"""Stand-ins for llm_api_client, shared with the paper's tests: `FakeAPIClient` and `fake_completion`."""
from __future__ import annotations

import threading
from collections.abc import Callable
from types import SimpleNamespace


class FakeAPIClient:
    """A stand-in for `llm_api_client.APIClient` 0.2 with the surface the API backend uses.

    `make_requests` calls `self.api_call(**request)` for each request, as the real client does, so `replies(kwargs)`
    gets the arguments that a wrapper of `api_call` binds too. It returns a response (see `fake_completion`); an
    exception is a failed request (None in the result). `requests`: every request dict, in call order, without the
    record of its call (`call`) that the backend adds.
    """

    def __init__(self, replies: Callable[[dict], object | None], *, keep_history: bool = True) -> None:
        self.api_call = lambda **kwargs: replies(kwargs)
        self.requests: list[dict] = []
        self.history: list[dict] = []
        self.keep_history = keep_history
        self._lock = threading.Lock()

    def make_requests(self, requests: list[dict], *, max_workers: int | None = None, sanitize: bool = True,
                      timeout: float | None = None) -> list[object | None]:
        responses = []
        for request in requests:
            with self._lock:
                self.requests.append({key: value for key, value in request.items() if key != "call"})
            try:
                responses.append(self.api_call(**request))
            except Exception:
                responses.append(None)
            if self.keep_history:
                with self._lock:
                    self.history.append({"request": request, "response": responses[-1]})
        return responses


def fake_completion(content: str | None, *, reasoning: str | None = None, finish_reason: str | None = "stop",
                    prompt_tokens: int = 10, cached_tokens: int | None = None, completion_tokens: int = 5,
                    reasoning_tokens: int | None = None, model: str = "fake/model") -> SimpleNamespace:
    """A Chat Completions response shaped like LiteLLM's: `choices[0].message.content` (and `reasoning_content` when
    `reasoning` is given), `choices[0].finish_reason`, `usage` with the token details, and `model`."""
    message = SimpleNamespace(role="assistant", content=content)
    if reasoning is not None:
        message.reasoning_content = reasoning
    details = [None if count is None else SimpleNamespace(**{name: count}) for name, count in (
        ("cached_tokens", cached_tokens), ("reasoning_tokens", reasoning_tokens))]
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                            prompt_tokens_details=details[0], completion_tokens_details=details[1])
    return SimpleNamespace(model=model, usage=usage,
                           choices=[SimpleNamespace(index=0, message=message, finish_reason=finish_reason)])
