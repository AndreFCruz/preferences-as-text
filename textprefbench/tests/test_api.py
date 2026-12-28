"""The Chat Completions backend: requests, replies, waits and stops around a stand-in client (`install_api`, a fake
clock), then the real client and LiteLLM against a local server."""
import collections
import json
import logging
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import fakes
import llm_fakes
import numpy as np
import pytest
from api_fakes import KEY, URL, install_api, run_task, script_env, user_text
from loopback_server import serve

from textprefbench import fileio, testing
from textprefbench.data import Benchmark
from textprefbench.errors import InputError, MissingExtra, RunStopped
from textprefbench.llm import api, settings, store, tasks
from textprefbench.llm.api import ChatAPIBackend
from textprefbench.llm.backends import Request, Unanswered

MODEL = "openai/test-model"
DS = "amazon_x"
AZURE = {"AZURE_API_KEY": KEY, "AZURE_API_BASE": "https://resource.example.org/", "AZURE_API_VERSION": "2025-01-01"}


class HTTPError(Exception):
    """An error as LiteLLM raises it, caused by a response of the endpoint."""

    def __init__(self, status: int, message: str = "", **headers) -> None:
        super().__init__(f"litellm.XError: OpenAIException - {message}")
        self.status_code = status
        self.__cause__ = Exception("no use")
        self.__cause__.response = SimpleNamespace(status_code=status, headers={
            name.replace("_", "-"): value for name, value in headers.items()})


def options(*overrides):
    return settings.load(MODEL, "api", overrides=overrides)


def request(name, attempt=1):
    return Request((name, "item"), [{"role": "system", "content": "s"}, {"role": "user", "content": name}], attempt)


def ok(text="[[7]]", **kw):
    return lambda kwargs: testing.fake_completion(text, **kw)


def raising(error):
    def reply(kwargs):
        raise error
    return reply


def scripted(**answers):
    """Replies by user text: an exception is raised, a list is used up one per call; [[7]] when there is none."""
    def reply(kwargs):
        found = answers.get(user_text(kwargs))
        if isinstance(found, list):
            found = found.pop(0) if found else None
        if found is not None:
            raise found
        return testing.fake_completion("[[7]]")
    return reply


@pytest.fixture
def start(monkeypatch):
    """start(replies, **backend options) -> (started backend, record of the fake client, session)."""
    made = []

    def start(replies, **kw):
        record = install_api(monkeypatch, replies)
        made.append(ChatAPIBackend(kw.pop("model", MODEL), kw.pop("settings", None) or options(),
                                   **{"base_url": URL, "workers": 1, **kw}))
        return made[-1], record, made[-1].start()

    yield start
    for backend in made:
        backend.close()


def drain(backend, found=None):
    """Every settled request until nothing is pending (in `found`, also when the run stops)."""
    found = [] if found is None else found
    while backend.pending():
        found += backend.poll()
    return found


def sent(record):
    return [user_text(kwargs) for kwargs in record.clients[0].requests]


@pytest.fixture
def clock(monkeypatch):
    """A clock that moves only when a worker waits: call it with a started backend; `clock.now` in seconds. The waits
    are the package's, without jitter."""
    waits = api.FIRST_WAIT_S, api.GIVE_UP_S
    clock = SimpleNamespace(now=0.0)

    def drive(backend):
        monkeypatch.setattr(api, "FIRST_WAIT_S", waits[0])
        monkeypatch.setattr(api, "GIVE_UP_S", waits[1])
        monkeypatch.setattr(api.random, "uniform", lambda low, high: 1.0)
        monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: clock.now))
        wait = backend._lock.wait

        def waited(timeout=None):
            if timeout is not None and threading.current_thread().name.startswith("textprefbench-api"):
                clock.now += timeout
                timeout = 0.0
            return wait(timeout)

        backend._lock.wait = waited
        return backend

    clock.drive = drive
    return clock


# --- requests, replies and options -------------------------------------------------------------------------------


def test_client_limits_session_and_payload(start, monkeypatch):
    called = []
    monkeypatch.setenv("MY_KEY", KEY + "\r\n")  # a line end of a file, which no header may hold
    found = options("request.max_completion_tokens=1024", "retry_request.max_completion_tokens=4096")
    backend, record, session = start(lambda kwargs: called.append(kwargs) or testing.fake_completion("[[1]]"),
                                     settings=found, api_key_env="MY_KEY", max_rpm=np.int64(60), max_tpm=1000,
                                     timeout_s=30)
    assert record.clients[0].options == {"max_requests_per_minute": 60, "max_tokens_per_minute": 1000,
                                         "max_workers": 1, "max_delay_seconds": None, "keep_history": False}
    assert json.loads(json.dumps(session)) == {
        "endpoint": "http://localhost:8000", "api_base": URL,
        "client": {"max_rpm": 60, "max_tpm": 1000, "workers": 1, "timeout_s": 30}}
    backend.submit([request("a"), request("b", attempt=2)])
    drain(backend)
    first, second = record.clients[0].requests
    assert first == {"model": MODEL, "messages": request("a").chat, "temperature": 1.0, "max_completion_tokens": 1024}
    assert second["max_completion_tokens"] == 4096 and KEY not in str(record.clients[0].requests)
    assert called[0] == {**first, "api_base": URL, "api_key": KEY, "timeout": 30, "max_retries": 0, "num_retries": 0}
    assert record.clients[0].history == []


def test_reply_fields(start):
    backend, _, _ = start(ok("[[3]]", reasoning="thought", finish_reason="length", prompt_tokens=11, cached_tokens=4,
                             completion_tokens=8, reasoning_tokens=5, model="provider/model-2026"))
    backend.submit([request("a", attempt=3)])
    (reply,) = drain(backend)
    assert vars(reply) == {"key": ("a", "item"), "attempt": 3, "text": "[[3]]", "reasoning": "thought",
                           "finish_reason": "length", "prompt_tokens": 11, "cached_tokens": 4, "output_tokens": 8,
                           "reasoning_tokens": 5, "model": "provider/model-2026"}
    assert tasks.read_score(reply, options(), backend)[0]["score"] is None  # it did not end on its own
    bare = api.to_reply(request("a"), testing.fake_completion(None))
    assert (bare.text, bare.cached_tokens, bare.reasoning_tokens) == (None, None, None)


def test_reasoning_split_at_the_first_marker_is_joined_back():
    """LiteLLM splits `<think>` content at the first marker; with answer_after the last one counts."""
    split = ("Close the thought with ", " and write [[2]]? No, think more. Done.</think>[[8]]")
    reply = api.to_reply(request("a"), testing.fake_completion(split[1], reasoning=split[0]), "</think>")
    assert (reply.text, reply.reasoning) == ("</think>".join(split), None)
    row, _ = tasks.read_score(reply, options('answer_after="</think>"'), SimpleNamespace(count_tokens=len))
    assert (row["score"], row["answer"]) == (0.8, "[[8]]")
    cut = testing.fake_completion(None, reasoning="cut while thinking", finish_reason="length")
    assert api.to_reply(request("b"), cut, "</think>").text == "cut while thinking"


@pytest.mark.parametrize("model, base_url, key_env, env, root, key", [
    (MODEL, URL, None, {api.API_KEY_ENV: KEY}, URL, KEY),
    (MODEL, URL, None, {}, URL, "EMPTY"),  # never OPENAI_API_KEY, which `install_api` sets
    ("openai/gpt-x", None, None, {}, "https://api.openai.com/v1", KEY),
    ("azure/deployment", None, None, AZURE, "https://resource.example.org", KEY),
    ("azure/deployment", "https://gateway.example.org/x/", "MY_KEY", {**AZURE, "MY_KEY": "other-key"},
     "https://gateway.example.org/x", "other-key")])
def test_the_key_goes_to_its_own_endpoint(start, monkeypatch, model, base_url, key_env, env, root, key):
    called = []
    monkeypatch.delenv(api.API_KEY_ENV, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend, _, session = start(lambda kwargs: called.append(kwargs) or testing.fake_completion("[[1]]"), model=model,
                                base_url=base_url, api_key_env=key_env)
    backend.submit([request("a")])
    drain(backend)
    assert (called[0]["api_base"], called[0]["api_key"], session["api_base"]) == (root, key, root)
    assert called[0].get("api_version") == session.get("api_version") == ("2025-01-01" if "azure" in model else None)


@pytest.mark.parametrize("kw, message", [
    *(({"model": model}, "use openai/<name>") for model in ("my-model", "bedrock/m", " ")),
    *(({"base_url": url}, message) for url, message in [
        ("http://api.example.org/v1", "use HTTPS"), ("https://user:pw@api.example.org/v1", "without credentials"),
        ("https://api.example.org/v1?key=1", "query"), ("/v1", "without credentials"),
        ("https://api.example.org:99999/v1", "give the API root")]),
    ({"workers": 0}, "--workers must be a positive integer"), ({"max_rpm": True}, "--max-rpm"),
    ({"timeout_s": -1}, "--timeout must be a positive number"), ({"max_requests": 0}, "--max-requests"),
    ({"max_tpm": 0, "flags": {"max_tpm": "--param max_api_tpm"}}, "^--param max_api_tpm must be"),
    ({"api_key_env": "sk-MARKER"}, "^--api-key-env must name an environment variable .*, not hold the key$"),
    ({"api_key_env": "MY_KEY", "base_url": None}, "--api-key-env applies with --base-url"),
    ({"api_key_env": "UNSET_KEY"}, "the variable that --api-key-env names is not set"),
    ({"model": "openai/gpt-x", "base_url": None}, r"reads its key from \$OPENAI_API_KEY, which is not set"),
    ({"model": "azure/x", "base_url": None}, r"set \$AZURE_API_BASE"),
    ({"model": "azure/x"}, r"set \$AZURE_API_VERSION")])
def test_backend_refusals(monkeypatch, kw, message):
    install_api(monkeypatch, ok())
    for name in ("OPENAI_API_KEY", *AZURE):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(InputError, match=message):
        ChatAPIBackend(**{"model": MODEL, "settings": options(), "base_url": URL, **kw}).start()


def test_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "llm_api_client", None)
    with pytest.raises(MissingExtra, match=r"pip install 'textprefbench\[api\]'"):
        ChatAPIBackend(MODEL, options(), base_url=URL).start()


def test_prompts_above_max_tpm_are_refused(start):
    """Counted as the client then counts them, by the estimate."""
    backend, record, _ = start(ok(), max_tpm=1)
    with pytest.raises(InputError, match=r"^2 prompts exceed --max-tpm \(1 tokens; longest prompt about 3\)"):
        backend.preflight([request("a").chat, request("b" * 10).chat, request("c" * 9).chat])
    assert record.clients[0].count_messages_tokens(request("b" * 10).chat, model=MODEL) == 3


# --- failures ----------------------------------------------------------------------------------------------------


def test_waits_grow_and_a_request_that_keeps_failing_is_left_unanswered(start, clock, capsys):
    """One request always gets a 503: the others are answered meanwhile, and it is given up after MAX_CALLS calls."""
    times = []

    def reply(kwargs):
        if user_text(kwargs) != "bad":
            return testing.fake_completion("[[7]]")
        times.append(clock.now)
        raise HTTPError(503, "busy")

    backend, record, _ = start(reply)
    clock.drive(backend).submit([request("bad"), request("a"), request("b")])
    found = drain(backend)
    assert [item.key[0] for item in found] == ["a", "b", "bad"]
    assert found[-1] == Unanswered(("bad", "item"), "HTTP 503: busy")
    assert np.diff(times).tolist() == [2, 4, 8, 16, 32, *[60] * 6] and len(times) == api.MAX_CALLS
    warnings = capsys.readouterr().err.splitlines()
    assert warnings[0] == ("textprefbench: warning: 1 request failed (last: HTTP 503: busy); sending again after a "
                           "wait")
    assert len(warnings) < 10


@pytest.mark.parametrize("asked, waited", [("7", 7), ("0.5", 2), ("Wed, 21 Oct 2026 07:28:00 GMT", 2)])
def test_retry_after_is_honoured(start, clock, asked, waited):
    backend, _, _ = start(scripted(a=[HTTPError(429, "slow down", retry_after=asked)]))
    clock.drive(backend).submit([request("a")])
    assert [reply.text for reply in drain(backend)] == ["[[7]]"] and clock.now == waited


def test_sending_pauses_while_everything_fails(start, clock):
    """An outage of 10 minutes: few calls are spent on it, and every request is answered after it."""
    def reply(kwargs):
        if clock.now < 600:
            raise ConnectionError("refused")
        return testing.fake_completion("[[7]]")

    backend, record, _ = start(reply, workers=1)
    clock.drive(backend).submit([request(f"r{n}") for n in range(50)])
    assert {reply.text for reply in drain(backend)} == {"[[7]]"}
    assert len(sent(record)) < 50 + api.PAUSE_AFTER + 20 and clock.now < 700


def test_a_lasting_outage_stops_the_run(start, clock):
    backend, record, _ = start(raising(HTTPError(500, "down")))
    clock.drive(backend).submit([request(f"r{n}") for n in range(50)])
    with pytest.raises(RunStopped, match=r"^no request was answered in 30 minutes \(HTTP 500: down\): check "
                                         r"--base-url, --model and \$TEXTPREFBENCH_API_KEY.*; rerun to resume$"):
        drain(backend)
    assert 1800 <= clock.now < 2000 and len(sent(record)) < 50


@pytest.mark.parametrize("error, message", [
    (HTTPError(401, f"bad key {KEY}"), r"^HTTP 401: bad key \*\*\*: check --base-url, --model and \$TEXTPREFBENCH_API"),
    (HTTPError(403, "no access"), "HTTP 403: no access"), (HTTPError(404, "no model m"), "HTTP 404: no model m"),
    (HTTPError(429, "Error code: insufficient_quota"), "HTTP 429"),
    (HTTPError(400, "Budget has been exceeded! Current cost: 5"), "HTTP 400: Budget"),
    (HTTPError(429, "daily limit", retry_after="7200"), r"asks to wait 2.0 h \(HTTP 429: daily limit\)")])
def test_errors_that_no_wait_fixes_stop_at_once(start, monkeypatch, error, message):
    monkeypatch.setenv(api.API_KEY_ENV, KEY)
    backend, record, _ = start(scripted(b=error))
    monkeypatch.setattr(api, "GIVE_UP_S", 1800.0)
    backend.submit([request(name) for name in "abcd"])
    found = []
    with pytest.raises(RunStopped, match=message) as stop:
        drain(backend, found)
    assert [reply.key[0] for reply in found] == ["a"] and sent(record) == ["a", "b"]
    assert KEY not in str(stop.value)


def test_replies_in_flight_are_delivered_before_the_stop(start):
    out = threading.Event()

    def reply(kwargs):
        if user_text(kwargs) == "slow":
            out.set()
            time.sleep(0.2)
            return testing.fake_completion("[[7]]")
        out.wait(10)
        raise HTTPError(401, "x" * 1000)

    backend, _, _ = start(reply, workers=2)
    backend.submit([request("slow"), request("fails"), request("never sent")])
    found = []
    with pytest.raises(RunStopped) as stop:
        drain(backend, found)
    assert [reply.key[0] for reply in found] == ["slow"] and len(str(stop.value)) < 450  # the message is shortened


@pytest.mark.parametrize("error", [HTTPError(413, "large"), type("ContextWindowExceededError", (HTTPError,), {})(400),
                                   HTTPError(400, "not allowed")])
def test_a_refused_request_uses_an_attempt(start, error):
    backend, record, _ = start(scripted(bad=error))
    backend.submit([request("bad"), request("a")])
    replies = {reply.key[0]: reply for reply in drain(backend)}
    assert (replies["bad"].finish_reason, replies["bad"].text) == ("error", None) and len(sent(record)) == 2
    assert tasks.read_score(replies["bad"], options(), backend)[0]["score"] is None


def test_a_setting_every_request_is_refused_for_stops_early(start):
    """400s are held back until the next reply: MAX_REFUSED in a row stop the run and use no attempt, also after a
    reply (a model that is gone), and for the retry_request fields, though first attempts are answered; a few settle
    once nothing else is left."""
    wrong = HTTPError(400, "unknown field")
    backend, record, _ = start(raising(wrong))
    backend.submit([request(f"r{n}") for n in range(50)])
    with pytest.raises(RunStopped, match=r"refused 20 requests in a row \(HTTP 400: unknown field\): check "
                                         r"the settings \(--set request\.\*"):
        backend.poll()
    assert len(sent(record)) == api.MAX_REFUSED

    replies = [testing.fake_completion("[[5]]")]
    backend, _, _ = start(lambda kwargs: replies.pop() if replies else raising(wrong)(kwargs))
    backend.submit([request(f"r{n}") for n in range(50)])
    found = []
    with pytest.raises(RunStopped, match="refused 20 requests in a row"):
        drain(backend, found)
    assert [reply.text for reply in found] == ["[[5]]"]

    def refuse_retries(kwargs):
        if "seed" in kwargs:
            raise wrong
        return testing.fake_completion("no score")

    backend, _, _ = start(refuse_retries, settings=options("retry_request.seed=1"))
    backend.submit([request(f"r{n}", attempt=1 + n % 2) for n in range(50)])
    found = []
    with pytest.raises(RunStopped, match=r"--set retry_request\.\*"):
        drain(backend, found)
    assert {reply.attempt for reply in found} == {1}

    backend, _, _ = start(raising(wrong))
    backend.submit([request("a"), request("b")])
    assert [reply.finish_reason for reply in drain(backend)] == ["error", "error"]


def test_max_requests_counts_every_call(start):
    backend, record, _ = start(scripted(a=[HTTPError(500, "down")]), max_requests=3)
    backend.submit([request(name) for name in "abcd"])
    found = []
    with pytest.raises(RunStopped, match=r"^--max-requests reached \(3 requests sent; the last failure: HTTP 500: "
                                         r"down\); rerun to resume$"):
        drain(backend, found)
    assert len(sent(record)) == 3 and len(found) == 2


# --- runs --------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bench(fake_benchmark):
    return Benchmark(fake_benchmark)


def score_run(bench, out, model=MODEL, **kw):
    """Score the pairs of two users with the api backend."""
    found = settings.load(model, "api")
    task = llm_fakes.task(bench, DS, "test", max_users=2)
    return task, run_task(bench, out, DS, "test", task, lambda: ChatAPIBackend(
        model, found, **{"base_url": URL, "workers": 2, **kw}), backend="api", model=model, options=found, max_users=2)


def test_a_run_keeps_what_was_answered_and_a_rerun_asks_the_rest(monkeypatch, bench, tmp_path):
    """A request that keeps failing leaves no row and uses no attempt; the run goes on and ends with a stop."""
    bad, calls = [], collections.Counter()

    def reply(kwargs):
        text = user_text(kwargs)
        calls[text] += 1
        if not bad:
            bad.append(text)
        if text == bad[0] and calls[text] <= api.MAX_CALLS:
            raise HTTPError(500, f"trouble with {KEY}")
        return testing.fake_completion("[[6]]")

    install_api(monkeypatch, reply)
    monkeypatch.setenv(api.API_KEY_ENV, KEY)
    with pytest.raises(RunStopped, match=r"^1 request kept failing \(1 x HTTP 500: trouble with \*\*\*\); rerun to "
                                         "ask them again$"):
        score_run(bench, tmp_path)
    answers = tmp_path / DS / "test" / "part-0-of-1" / store.ANSWERS
    before = len(list(fileio.iter_jsonl(answers)))
    task, _ = score_run(bench, tmp_path)
    rows = list(fileio.iter_jsonl(answers))
    assert before == len(task.keys()) - 1 and sorted(calls.values())[-2:] == [1, api.MAX_CALLS + 1]
    assert sorted((row["user_id"], row["item_id"]) for row in rows) == sorted(task.keys())
    assert {(row["attempt"], row["score"]) for row in rows} == {(1, 0.6)}
    assert not any(KEY in path.read_text() for path in tmp_path.rglob("*.json*"))


@pytest.mark.parametrize("model, spellings, changes", [
    ("azure/deployment", [None], {"AZURE_API_BASE": "https://other-resource.example.org"}),
    ("azure/deployment", [None], {"AZURE_API_VERSION": "2025-04-01-preview"}),
    (MODEL, [URL, "HTTP://LOCALHOST:8000/v1/"], {"base_url": "http://localhost:8000/other/"}),
    (MODEL, ["https://api.example.org/v1", "https://API.example.org:443/v1/"],
     {"base_url": "https://api.example.org:8443/v1"})])
def test_a_run_resumes_only_on_its_endpoint(monkeypatch, bench, tmp_path, model, spellings, changes):
    """A model name means a model at one API root (and Azure version), in any spelling of its URL."""
    record = install_api(monkeypatch, ok())
    for name, value in AZURE.items():
        monkeypatch.setenv(name, value)
    for base_url in spellings:
        with pytest.raises(RunStopped, match="--max-requests reached"):
            score_run(bench, tmp_path, model, base_url=base_url, max_requests=1)
    for name, value in changes.items():
        if name.isupper():
            monkeypatch.setenv(name, value)
    with pytest.raises(InputError, match="holds a run with a different api_(base|version) "):
        score_run(bench, tmp_path, model, base_url=changes.get("base_url"))
    assert record.clients[-1].requests == []


def test_a_backend_for_another_model_is_refused(monkeypatch, bench, tmp_path):
    install_api(monkeypatch, ok())
    task = llm_fakes.task(bench, DS, "test", max_users=1)
    with pytest.raises(InputError, match="the backend has another model or other settings than the run folder"):
        run_task(bench, tmp_path, DS, "test", task, lambda: ChatAPIBackend("openai/other", options(), base_url=URL),
                 backend="api", model=MODEL, options=options(), max_users=1)
    assert not list(tmp_path.rglob("run.json"))


# --- the real client ---------------------------------------------------------------------------------------------


@pytest.fixture
def real(monkeypatch):
    """real(respond, **backend options) -> (started backend, the bodies the server got): the installed llm_api_client
    and LiteLLM against a local server, with a dead proxy in the environment and waits of 10 ms."""
    pytest.importorskip("llm_api_client")
    made, servers = [], []
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv(api.API_KEY_ENV, KEY)
    monkeypatch.setattr(api, "FIRST_WAIT_S", 0.01)

    def real(respond, found=None, **kw):
        bodies = []

        def answer(body):
            bodies.append(json.loads(body))
            return respond(bodies[-1]["messages"][-1]["content"], len(bodies))

        url, server = serve(answer)
        servers.append(server)
        made.append(ChatAPIBackend(MODEL, found or options(), **{"base_url": url, "workers": 2, "timeout_s": 5, **kw}))
        made[-1].start()
        return made[-1], bodies

    yield real
    for backend in made:
        backend.close()
    for server in servers:
        server.shutdown()
        server.server_close()


def completion(text, finish_reason="stop"):
    return 200, {"id": "x", "object": "chat.completion", "created": 1, "model": "served", "choices": [
        {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}


def failure(status, message, **error):
    return status, {"error": {"message": message, "type": "x", **error}}


def test_real_client_replies_and_failures(real, caplog, capfd):
    """Past the proxy, one POST per call; the message of a stop is the provider's; no log or warning quotes the key,
    a prompt or a reply."""
    caplog.set_level(logging.DEBUG)

    def respond(text, n):
        if n == 1:
            return failure(503, "busy")
        return {"long": failure(400, "This model's maximum context length is 10 tokens. However, you requested 20"),
                "cut": completion("[[2]]", "length")}.get(text) or completion(f"REPLY-{text} [[7]]")

    backend, bodies = real(respond, workers=1)
    backend.submit([request(name) for name in ("PROMPT", "long", "cut", "b")])
    replies = {reply.key[0]: (reply.text, reply.finish_reason, reply.output_tokens) for reply in drain(backend)}
    assert replies == {"PROMPT": ("REPLY-PROMPT [[7]]", "stop", 2), "b": ("REPLY-b [[7]]", "stop", 2),
                       "long": (None, "error", None), "cut": ("[[2]]", "length", 2)}
    assert len(bodies) == 5 and bodies[0].keys() == {"model", "messages", "temperature"}
    out = capfd.readouterr()
    logged = " ".join(record.getMessage() for record in caplog.records if record.name != "openai._base_client")
    assert "warning: 1 request failed (last: HTTP 503: busy)" in out.err
    for secret in (KEY, "PROMPT", "REPLY"):
        assert secret not in out.out + out.err + logged


@pytest.mark.parametrize("answer, message", [
    (failure(401, f"bad key {KEY}"), r"^HTTP 401: bad key \*\*\*: check"),
    (failure(404, "The model `m` does not exist"), "^HTTP 404: The model `m` does not exist: check"),
    (failure(429, "You exceeded your current quota", code="insufficient_quota"), "^HTTP 429: You exceeded your")])
def test_real_client_stops(real, answer, message):
    backend, bodies = real(lambda text, n: answer)
    backend.submit([request(name) for name in "abc"])
    with pytest.raises(RunStopped, match=message):
        drain(backend)
    assert len(bodies) <= 2  # the calls of both workers


def test_real_client_honours_retry_after_and_names_a_refused_connection(real, monkeypatch):
    monkeypatch.setattr(api, "MAX_CALLS", 2)
    backend, bodies = real(lambda text, n: completion("[[7]]") if n > 1 else (*failure(429, "slow"), {
        "Retry-After": "0.5"}), workers=1)
    started = time.monotonic()
    backend.submit([request("a")])
    assert drain(backend)[0].text == "[[7]]" and time.monotonic() - started >= 0.5 and len(bodies) == 2
    dead, _ = real(None, base_url="http://127.0.0.1:9/v1")
    dead.submit([request("a")])
    (unanswered,) = drain(dead)
    assert "Connection refused" in unanswered.reason


def test_run_stopped_with_calls_out_exits_at_once(tmp_path):
    """SIGTERM with calls out: exit 3 at once, not after the calls return, and no shard lock left."""
    pytest.importorskip("llm_api_client")
    received, release = threading.Semaphore(0), threading.Event()

    def slow(body):  # answers nothing
        received.release()
        release.wait(120)

    url, server = serve(slow, daemon_threads=True)
    root = fakes.make_dataset_dir(tmp_path / "bench", baselines=False, linking=False)
    command = [sys.executable, "-m", "textprefbench", "run", "--data", str(root), "--backend", "api", "--model",
               "openai/test", "--base-url", url, "--out", str(tmp_path / "out"), "--dataset", DS, "--max-users",
               "2", "--workers", "2", "--timeout", "120", "--yes"]
    process = subprocess.Popen(command, env=script_env(drop=("HF_HUB_OFFLINE",)),  # api runs refuse offline
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert received.acquire(timeout=60) and received.acquire(timeout=10), "the calls never reached the server"
        stopped = time.monotonic()
        process.terminate()
        _, err = process.communicate(timeout=30)
        assert time.monotonic() - stopped < 15
    finally:
        process.kill()
        release.set()
        server.shutdown()
        server.server_close()
    assert process.returncode == 3, err
    assert "stopped by SIGTERM" in err and "dropped unsaved" in err
    assert not list((tmp_path / "out").rglob(".lock"))
