"""The Chat Completions backend: an OpenAI(-compatible) or Azure endpoint, through llm_api_client and LiteLLM ([api]
extra). The user-facing rules are in docs/models.md ("API endpoints").

Worker threads send one request per call, without retries inside LiteLLM. Outcomes of a call:
- a reply, scored only if it ended on its own (finish_reason "stop");
- a refusal, a 4xx about the request: a Reply without text, which uses an attempt. One that may come from the settings
  is held back until the next reply to a request of its kind; MAX_REFUSED in a row stop the run;
- a failure that may pass (429, 5xx, timeout, connection): sent again after a growing wait, up to MAX_CALLS times, then
  left Unanswered. Once PAUSE_AFTER requests fail with no reply in between, all sending pauses for such waits, and
  the failures count for no request; GIVE_UP_S of that stop the run;
- a failure that no wait fixes (key, model name, budget): the run stops.
After a stop, `poll` returns the replies of the calls in flight and then raises RunStopped; a rerun resumes.
"""
from __future__ import annotations

import collections
import functools
import heapq
import itertools
import logging
import os
import random
import re
import sys
import threading
import time
import warnings
import weakref
from collections.abc import Iterable, Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from textprefbench.errors import InputError, RunStopped, check_int, check_number, counted, require, warn
from textprefbench.llm.backends import Chat, Reply, Request, Unanswered, estimate_tokens
from textprefbench.llm.settings import checked

if TYPE_CHECKING:
    from textprefbench.llm.settings import Settings

FIRST_WAIT_S, LONGEST_WAIT_S = 2.0, 60.0  # the wait after a failure doubles from the first to the longest
MAX_CALLS = 12  # calls of one request that may fail before it is left unanswered: about 7 minutes of waits
PAUSE_AFTER = 5  # requests failed with no reply in between that pause all sending
GIVE_UP_S = 1800.0  # seconds without a reply since sending paused, or asked for by Retry-After, that stop the run
MAX_REFUSED = 20  # requests refused in a row that stop the run
WARN_EVERY_S = 60.0  # between warnings about failed requests
QUEUE_PER_WORKER = 4  # requests kept submitted per worker thread (plus room for the refusals held back)
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")  # the hosts --base-url may reach over plain http
API_KEY_ENV = "TEXTPREFBENCH_API_KEY"  # the variable read for the key of a --base-url endpoint
# The providers of --model (its prefix): the API root without --base-url (azure: $AZURE_API_BASE) and the key's variable
PROVIDERS = {"openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"), "azure": (None, "AZURE_API_KEY")}
AZURE_BASE_ENV, AZURE_VERSION_ENV = "AZURE_API_BASE", "AZURE_API_VERSION"
# How messages name the options: those of `textprefbench run`; a caller with other options passes its own as `flags`
FLAGS = {"base_url": "--base-url", "max_rpm": "--max-rpm", "max_tpm": "--max-tpm", "workers": "--workers",
         "timeout_s": "--timeout", "max_requests": "--max-requests"}
ERROR = "error"  # the finish_reason of a refused request
REFUSALS = ("ContextWindowExceededError", "ContentPolicyViolationError")  # LiteLLM's errors about one request (or 413)
PASSING = (408, 409, 425, 429)  # 4xx statuses that a later call may not get
FATAL = (401, 402, 403, 404)
NO_WAIT_HELPS = re.compile(r"insufficient_quota|budget_exceeded|ExceededBudget|budget (has been )?exceeded"
                           r"|CERTIFICATE_VERIFY_FAILED", re.IGNORECASE)
QUIET = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "llm_api_client", "openai", "httpx")  # they would log each call
_LIVE: weakref.WeakSet[ChatAPIBackend] = weakref.WeakSet()  # every started backend


def check_base_url(base_url: str, name: str = "--base-url") -> str:
    """The API root to send to, as run.json records it: one text for any spelling (case of the scheme and host, the
    default port, final /s). InputError unless it is https (or http on this machine) without credentials or query."""
    try:
        url = urlsplit(base_url)
        port = url.port  # a malformed port raises here
    except (TypeError, ValueError, AttributeError):
        raise InputError(f"{name}: give the API root, e.g. https://host/v1") from None
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise InputError(f"{name}: provide the API base URL without credentials, query or fragment")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in LOCAL_HOSTS):
        raise InputError(f"{name}: use HTTPS, or HTTP on a local server (localhost, 127.0.0.1, ::1)")
    host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
    default = {"https": 443, "http": 80}[url.scheme]
    return f"{url.scheme}://{host}{'' if port in (None, default) else f':{port}'}{url.path.rstrip('/')}"


def check_api_key_env(base_url: str | None, api_key_env: str | None) -> None:
    """InputError unless --api-key-env (None: left out) names a set variable and comes with --base-url. The messages
    never quote the value: it may be a key given in place of its variable's name."""
    if api_key_env is None:
        return
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
        raise InputError("--api-key-env must name an environment variable (letters, digits and _), not hold the key")
    if base_url is None:
        raise InputError("--api-key-env applies with --base-url; without it the key is read from the provider's own "
                         "variable (e.g. OPENAI_API_KEY)")
    if not os.environ.get(api_key_env):
        raise InputError("the variable that --api-key-env names is not set: export the endpoint's key in it, or leave "
                         "--api-key-env out for a server that needs no key")


def to_reply(request: Request, response, answer_after: str = "") -> Reply:
    """The Reply of a Chat Completions response in LiteLLM's shape. With `answer_after`, the reasoning the provider
    split off is joined back to the content at the marker: servers split at the first marker, while the answer is the
    text after the last one (`parse.split_reply`), so the task splits the whole output, as for vLLM."""
    if not getattr(response, "choices", None):
        raise ValueError("the endpoint sent a response without a choice")
    choice, usage = response.choices[0], getattr(response, "usage", None)
    text, reasoning = choice.message.content, getattr(choice.message, "reasoning_content", None)
    if answer_after and reasoning is not None:
        text, reasoning = reasoning if text is None else reasoning + answer_after + text, None
    return Reply(key=request.key, attempt=request.attempt, text=text, reasoning=reasoning,
                 finish_reason=choice.finish_reason, prompt_tokens=getattr(usage, "prompt_tokens", None),
                 cached_tokens=getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
                 output_tokens=getattr(usage, "completion_tokens", None),
                 reasoning_tokens=getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
                 model=getattr(response, "model", None))


def calls_out() -> bool:
    """Whether a closed backend still has calls out. The interpreter's exit would wait for their threads: up to
    the timeout of a call, or the wait for the rate limit. The `textprefbench` command does not."""
    return any(backend._closed and backend._in_flight for backend in list(_LIVE))


class _Failure:
    """What a failed call says: LiteLLM's error, and its first cause (the provider's response, or a system error)."""

    def __init__(self, error: BaseException) -> None:
        chain = [error]
        while (cause := chain[-1].__cause__ or chain[-1].__context__) is not None:
            chain.append(cause)
        response = getattr(chain[-1], "response", None)  # None: there was none (LiteLLM's error then says HTTP 500)
        status = getattr(error, "status_code", None) if response is None else response.status_code
        text = " ".join(str(error).split()) or type(error).__name__
        text = text.partition("Exception - ")[2] or text  # the provider's message, without LiteLLM's class names
        if response is None and (first := str(chain[-1])) not in text:  # "Connection error." says too little
            text += f" ({first})"
        self.text = text if response is None else f"HTTP {status}: {text}"
        asked = "" if response is None else response.headers.get("retry-after", "")
        self.retry_after = float(asked) if re.fullmatch(r"\d+(\.\d+)?", asked) else 0.0  # not an HTTP date
        codes = " ".join(str(getattr(found, "code", None)) for found in chain)  # such as insufficient_quota
        if status in FATAL or NO_WAIT_HELPS.search(f"{codes} {text}"):
            self.outcome = "fatal"  # stop
        elif status is None or status in PASSING or not 400 <= status < 500:
            self.outcome = "failed"  # send again
        elif status == 413 or type(error).__name__ in REFUSALS:
            self.outcome = "refused"  # about this request
        else:
            self.outcome = "maybe"  # about this request, or about the settings of all


def _wait(failures: int) -> float:
    """Seconds to wait after the n-th failure: doubling, with jitter so that requests do not come back together."""
    return min(LONGEST_WAIT_S, FIRST_WAIT_S * 2 ** (failures - 1)) * random.uniform(0.75, 1.25)


class ChatAPIBackend:
    """Asks a Chat Completions endpoint (docs/models.md); `start()` makes the client and its worker threads.

    With `base_url`, the key is read from `$<api_key_env>`, else from `$API_KEY_ENV`, "EMPTY" if unset, so that LiteLLM
    never sends another provider's key from the environment to that host. `flags`: {parameter: option} over FLAGS."""

    name = "api"

    def __init__(self, model: str, settings: Settings, *, base_url: str | None = None,
                 api_key_env: str | None = None, ca_bundle: str | None = None, max_rpm: int = 500,
                 max_tpm: int = 2_000_000, workers: int = 16, timeout_s: float = 600,
                 max_requests: int | None = None, flags: Mapping[str, str] | None = None) -> None:
        self.provider = model.partition("/")[0]
        if "/" not in model or self.provider not in PROVIDERS:
            raise InputError(f"--model {model}: use openai/<name> (OpenAI, or any OpenAI-compatible endpoint with "
                             "--base-url URL; most providers offer one) or azure/<deployment>")
        check_api_key_env(base_url, api_key_env)
        self.flags = flag = {**FLAGS, **(flags or {})}
        self.max_rpm, self.max_tpm, self.workers = (check_int(value, flag[name], minimum=1) for name, value in (
            ("max_rpm", max_rpm), ("max_tpm", max_tpm), ("workers", workers)))
        self.timeout_s = check_number(timeout_s, flag["timeout_s"])
        self.max_requests = None if max_requests is None else check_int(max_requests, flag["max_requests"], minimum=1)
        root = base_url or PROVIDERS[self.provider][0] or os.environ.get(AZURE_BASE_ENV)
        if root is None:
            raise InputError(f"--model {model}: set ${AZURE_BASE_ENV} to the endpoint of the Azure resource, or give "
                             "it as --base-url")
        self.root = check_base_url(root, flag["base_url"] if base_url else f"${AZURE_BASE_ENV}")
        self.endpoint = self.root.removesuffix(urlsplit(self.root).path)
        self.key_env = (api_key_env or API_KEY_ENV) if base_url else PROVIDERS[self.provider][1]
        self.settings = checked(settings, "api")
        self.model, self.base_url, self.ca_bundle = model, base_url, ca_bundle
        self.queue_limit = QUEUE_PER_WORKER * self.workers + 2 * MAX_REFUSED  # the refusals held back never fill it
        self._client: Any = None  # llm_api_client.APIClient once started
        self._key = ""
        self._lock = threading.Condition()
        self._ready: collections.deque[Request] = collections.deque()  # to send for the first time, in submit order
        self._again: list[tuple[float, int, Request]] = []  # heap of failed requests: (when to send, order, request)
        self._order = itertools.count()
        self._done: list[Reply | Unanswered] = []  # not yet returned by poll
        self._pending = self._in_flight = self._calls = 0  # _calls: all calls made
        self._failures: collections.Counter[tuple] = collections.Counter()  # failed calls by request key
        self._failing: set[tuple] = set()  # keys of the requests failed since the last reply
        self._pauses, self._paused_at, self._resume_at = 0, 0.0, 0.0  # pauses in a row, the last one's start and end
        self._down_since: float | None = None  # when the first of the pauses in a row began
        self._held: dict[bool, list[Reply]] = {}  # refusals since the last reply, by request kind (True: retry_request)
        self._warned, self._next_warning = 0, 0.0  # failures not yet in a warning, when the next one is due
        self._last_error = ""
        self._stopped: str | None = None  # why no further request is sent
        self._closed = False

    def start(self) -> dict:
        """Make the client and start the workers; the session fields: the endpoint, the API root and (Azure) version,
        which belong to the run's identity, and the client's limits."""
        bound = self._call_arguments()
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # no cost map from the network
        if self.ca_bundle:
            os.environ["SSL_CERT_FILE"] = str(self.ca_bundle)  # which LiteLLM reads
        if (host := urlsplit(self.root).hostname) in LOCAL_HOSTS:  # a cluster's proxy cannot reach this machine
            hosts = (os.environ.get("no_proxy") or os.environ.get("NO_PROXY") or host).split(",")
            os.environ["no_proxy"] = os.environ["NO_PROXY"] = ",".join(dict.fromkeys([*hosts, host]))
        module = require("llm_api_client", "api")
        for name in QUIET:
            logging.getLogger(name).setLevel(logging.CRITICAL)  # they quote prompts, replies and arguments
        warnings.filterwarnings("ignore", message="Pydantic serializer warnings")  # LiteLLM's, which quote the reply
        self._client = module.APIClient(
            max_requests_per_minute=self.max_rpm, max_tokens_per_minute=self.max_tpm, max_workers=1,
            max_delay_seconds=None, keep_history=False)
        if (litellm := sys.modules.get("litellm")) is not None:
            litellm.suppress_debug_info = True  # a help banner on stdout for each failure
        # as `preflight` counts them, without LiteLLM's tokenizers (some are downloaded)
        self._client.count_messages_tokens = lambda messages, **unused: estimate_tokens(messages)
        self._client.api_call = functools.partial(self._call, self._client.api_call, bound)
        _LIVE.add(self)
        for number in range(self.workers):
            threading.Thread(target=self._work, name=f"textprefbench-api-{number}", daemon=True).start()
        version = {"api_version": bound["api_version"]} if "api_version" in bound else {}
        return {"endpoint": self.endpoint, "api_base": self.root, **version,
                "client": {"max_rpm": self.max_rpm, "max_tpm": self.max_tpm, "workers": self.workers,
                           "timeout_s": self.timeout_s}}

    def _call_arguments(self) -> dict:
        """The arguments of every call besides the request: the endpoint, the key, the timeout, and no retries, which
        --max-requests would not count."""
        self._key = os.environ.get(self.key_env, "").strip() or ("EMPTY" if self.base_url else "")
        if not self._key:
            raise InputError(f"--model {self.model} reads its key from ${self.key_env}, which is not set")
        bound = {"api_base": self.root, "api_key": self._key, "timeout": self.timeout_s, "max_retries": 0,
                 "num_retries": 0}
        if self.provider == "azure":
            if not (version := os.environ.get(AZURE_VERSION_ENV)):
                raise InputError(f"--model {self.model}: set ${AZURE_VERSION_ENV} to the API version of the resource")
            bound["api_version"] = version
        return bound

    def preflight(self, chats: Iterable[Chat]) -> None:
        """Refuse prompts above --max-tpm, which the client never sends."""
        if over := [tokens for chat in chats if (tokens := estimate_tokens(chat)) > self.max_tpm]:
            limit = self.flags["max_tpm"]
            raise InputError(f"{counted(len(over), 'prompt')} {'exceeds' if len(over) == 1 else 'exceed'} {limit} "
                             f"({self.max_tpm} tokens; longest prompt about {max(over)}), which the client never "
                             f"sends: raise {limit}")

    def submit(self, requests: Sequence[Request]) -> None:
        if self._client is None:
            raise RuntimeError("ChatAPIBackend.start() must make the client first")
        with self._lock:
            self._ready.extend(requests)
            self._pending += len(requests)
            self._lock.notify_all()

    def poll(self) -> list[Reply | Unanswered]:
        """The requests settled since the last call, waiting for one; [] when nothing is pending. RunStopped once
        sending has stopped and every reply in flight has been returned."""
        with self._lock:
            while not self._done:
                if not self._pending:
                    return []
                if self._stopped is not None and not self._in_flight:
                    raise RunStopped(self._stopped)
                if self._pending == sum(map(len, self._held.values())):  # nothing else is left to tell
                    self._done, self._held = sum(self._held.values(), []), {}
                    break
                self._lock.wait(1)
            done, self._done = self._done, []
            self._pending -= len(done)
            return done

    def pending(self) -> int:
        with self._lock:
            return self._pending

    def count_tokens(self, text: str | None) -> int | None:
        """None: the endpoint's tokenizer is unknown here (reasoning tokens come from the provider's usage)."""
        return None

    def prompt_tokens(self, chat: Chat, limit: int | None = None) -> int:
        return estimate_tokens(chat)

    def close(self) -> None:
        """Stop the workers. Replies in flight or not yet returned by `poll` are dropped, and their number printed,
        since the endpoint may charge for them."""
        with self._lock:
            self._closed = True
            dropped = self._in_flight + len(self._done)
            self._lock.notify_all()
        if dropped:
            warn(f"{counted(dropped, 'request')} in flight or answered {'was' if dropped == 1 else 'were'} dropped "
                 f"unsaved (the endpoint may charge for {'it' if dropped == 1 else 'them'})")

    # --- workers ---------------------------------------------------------------------------------------------

    def _work(self) -> None:
        while (request := self._next()) is not None:
            result, sent = self._send(request)
            with self._lock:
                self._in_flight -= 1
                if not self._closed:
                    self._settle(request, result, sent)
                self._lock.notify_all()

    def _next(self) -> Request | None:
        """The next request to send (a failed one whose wait is over first), counted in flight; None once closed."""
        with self._lock:
            while not self._closed:
                now = time.monotonic()
                wake = max(self._resume_at, self._again[0][0] if self._again and not self._ready else 0.0)
                if self._stopped is not None or not (self._ready or self._again):
                    wake = None
                elif self.max_requests is not None and self._calls >= self.max_requests:
                    if not self._in_flight:
                        last = f"; the last failure: {self._last_error}" if self._last_error else ""
                        self._stop(f"{self.flags['max_requests']} reached ({counted(self._calls, 'request')} sent"
                                   f"{last})")
                    wake = None
                elif wake <= now:
                    self._in_flight += 1
                    self._calls += 1
                    if self._again and self._again[0][0] <= now:
                        return heapq.heappop(self._again)[2]
                    return self._ready.popleft()
                self._lock.wait(None if wake is None else wake - now)
        return None

    def _send(self, request: Request) -> tuple[Reply | Exception, float]:
        """(the reply, or the error, of one call through the client, when it was sent)."""
        call = SimpleNamespace(response=None, error=None, sent=time.monotonic())
        kind = self.settings.retry_request if request.attempt > 1 else {}
        try:
            self._client.make_requests([{"model": self.model, "messages": request.chat, **self.settings.request, **kind,
                                         "call": call}], sanitize=False)
            return call.error or to_reply(request, call.response, self.settings.answer_after), call.sent
        except Exception as error:
            return call.error or error, call.sent

    def _call(self, send, bound: dict, *, call: SimpleNamespace, **request):
        """The client's `api_call`: keeps the response or the error in `call`, since the client returns None for any
        error, and binds the key here, where neither the client's logs nor its history see it."""
        if self._closed or self._stopped is not None:  # while the request waited for the rate limit
            raise RuntimeError("not sent: the run has stopped")
        call.sent = time.monotonic()
        try:
            call.response = send(**request, **bound)
        except Exception as error:
            call.error = error
            raise
        return call.response

    # --- outcomes (the caller holds the lock) ----------------------------------------------------------------

    def _settle(self, request: Request, result: Reply | Exception, sent: float) -> None:
        kind = request.attempt > 1 and bool(self.settings.retry_request)
        if isinstance(result, Reply):
            self._endpoint_works(request)
            self._done += [*self._held.pop(kind, []), result]
            return
        failure = _Failure(result)
        text = failure.text.replace(self._key, "***")
        self._last_error = text if len(text) <= 300 else text[:300] + "..."
        if failure.outcome == "fatal":
            self._stop(f"{self._last_error}: check {self._hint()}")
        elif failure.outcome == "failed":
            self._retry(request, sent, failure.retry_after)
        else:
            self._refuse(request, kind, certain=failure.outcome == "refused")

    def _endpoint_works(self, request: Request) -> None:
        """The endpoint answered or refused `request`: its failures and the pause of all sending are over."""
        self._failures.pop(request.key, None)
        self._failing.clear()
        self._pauses, self._resume_at, self._down_since = 0, 0.0, None

    def _refuse(self, request: Request, kind: bool, certain: bool) -> None:
        self._endpoint_works(request)
        self._warn(f"refused by the endpoint, which uses an attempt (last: {self._last_error})")
        refusal = Reply(key=request.key, attempt=request.attempt, text=None, reasoning=None, finish_reason=ERROR,
                        prompt_tokens=None, cached_tokens=None, output_tokens=None, reasoning_tokens=None, model=None)
        if certain:
            self._done.append(refusal)
            return
        held = self._held.setdefault(kind, [])
        held.append(refusal)
        if len(held) >= MAX_REFUSED:
            self._stop(f"the endpoint refused {len(held)} requests in a row ({self._last_error}): "
                       f"check the settings (--set {'retry_request' if kind else 'request'}.*; other settings need a "
                       f"new run folder) and {self._hint()}")

    def _retry(self, request: Request, sent: float, asked: float) -> None:
        """Send a failed request again after a wait (at least the `asked` seconds), or leave it unanswered, or stop."""
        now = time.monotonic()
        self._failing.add(request.key)
        if asked > GIVE_UP_S:
            self._stop(f"the endpoint asks to wait {asked / 3600:.1f} h ({self._last_error})")
            return
        if paused := len(self._failing) >= PAUSE_AFTER:
            self._down_since = self._down_since or now
            if now - self._down_since >= GIVE_UP_S:
                self._stop(f"no request was answered in {GIVE_UP_S / 60:.0f} minutes ({self._last_error}): check "
                           f"{self._hint()}, or lower {self.flags['max_rpm']} or {self.flags['workers']}")
                return
            if sent >= self._paused_at:  # not one of the calls that were out when the pause began
                self._pauses, self._paused_at = self._pauses + 1, now
                self._resume_at = now + max(_wait(self._pauses), asked)
            when = self._resume_at
        else:
            self._failures[request.key] += 1
            if (failures := self._failures[request.key]) >= MAX_CALLS:
                del self._failures[request.key]
                self._done.append(Unanswered(request.key, self._last_error))
                return
            when = now + max(_wait(failures), asked)
        self._warn(f"failed (last: {self._last_error}); " + (
            f"all sending waits {when - now:.0f} s, and the run stops after {GIVE_UP_S / 60:.0f} minutes without a "
            "reply" if paused else "sending again after a wait"))
        heapq.heappush(self._again, (when, next(self._order), request))

    def _warn(self, what: str) -> None:
        """Warn about failed requests, once in WARN_EVERY_S."""
        self._warned += 1
        if (now := time.monotonic()) >= self._next_warning:
            warn(f"{counted(self._warned, 'request')} {what}")
            self._warned, self._next_warning = 0, now + WARN_EVERY_S

    def _hint(self) -> str:
        return f"{self.flags['base_url'] + ', ' if self.base_url else ''}--model and ${self.key_env}"

    def _stop(self, reason: str) -> None:
        self._stopped = self._stopped or f"{reason}; rerun to resume"
