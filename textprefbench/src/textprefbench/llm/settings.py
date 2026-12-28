"""Per-model settings: how to switch reasoning on, where the answer starts, sampling, engine and request options.

`llm/models/default.toml` applies to every vLLM model, `llm/models/api/default.toml` to every API (and stub) model. A
file of the same folder whose name occurs in the model's name adds to it, and `--set section.key=value` overrides
both. A new model therefore needs no code, and often no file. A `[profile]` table of a file holds the settings that
differ for the profile task (`textprefbench profile`), whose prompts hold all of a user's reviews.
"""
from __future__ import annotations

import copy
import datetime
import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from textprefbench.errors import InputError, check_int
from textprefbench.text.parse import SCORING_RULE

MODELS = Path(__file__).parent / "models"
BACKENDS = ("vllm", "api", "stub")
TASKS = ("score", "profile")
PROFILE = "profile"  # the table of a settings file that applies to the profile task only
_BACKEND_SECTIONS = {"vllm": ("template", "sampling", "engine"), "api": ("request", "retry_request")}  # of one backend
KEY = re.compile(r"[\w-]+(\.[\w-]+)*", re.ASCII)  # a dotted settings key, e.g. sampling.max_tokens
HUB_ID = re.compile(r"[\w.-]+/[\w.-]+")  # a Hugging Face model id, org/name
COMMIT = re.compile(r"[0-9a-f]{40}")  # a full commit of a Hub repository
_DATES = (datetime.date, datetime.time)  # datetime.datetime is a date
# Request fields (also in extra_body) that the backend or an option of the command sets, or with which LiteLLM would
# resend a request, answer it itself or send it elsewhere
_NOT_REQUEST = re.compile(r"(model|messages|stream|timeout|client|call|logger_fn|azure|api_base|base_url|api_version"
                          r"|deployment_id|custom_llm_provider|organization|project|model_list|mock_.*"
                          r"|.*(retry|retries|fallback|router).*)", re.IGNORECASE)
# Keys that may hold a credential, at any level: HTTP headers, and names of secrets (KEY allows hyphens: x-api-key).
_SECRET = re.compile(r"(?:api|subscription)[_-]?key|secret|password|passwd|authori[sz]ation|credential|bearer|cookie"
                     r"|access[_-]?token|(?:^|[_-])token$|headers$", re.IGNORECASE)
# Sampling options the backend sets itself.
_FIXED_SAMPLING = {"skip_special_tokens": "the vllm backend keeps special tokens, because some models end their "
                                          "reasoning with one"}


@dataclass
class Settings:
    answer_after: str = ""  # the answer is the text after its last occurrence; "" reads the whole reply
    template: dict = field(default_factory=dict)  # arguments of the chat template, such as the reasoning effort (vLLM)
    sampling: dict = field(default_factory=dict)  # vLLM SamplingParams; the model's generation config fills the rest
    engine: dict = field(default_factory=dict)  # vLLM LLM(...) arguments; HARDWARE ones may differ between sessions
    request: dict = field(default_factory=dict)  # Chat Completions fields of every request (API)
    retry_request: dict = field(default_factory=dict)  # fields merged over `request` from the second attempt on (API)
    max_prompt_tokens: int = 0  # profile task: longer profiler prompts are shortened (`text.fit`); 0: no limit

    def update(self, values: dict) -> None:
        """Merge `values` (parsed TOML): sections are updated key by key, nested tables too (a value that is not a
        table replaces the old one, lists included); answer_after and max_prompt_tokens are replaced."""
        names = list(asdict(self))
        for key, value in values.items():
            if key not in names:
                raise InputError(f"unknown setting {key!r}: use one of {', '.join(names)}")
            current = getattr(self, key)
            if key == "max_prompt_tokens":
                value = check_int(value, "max_prompt_tokens (0: no limit)")
            if not isinstance(value, type(current)):
                raise InputError(f"{key} must be text" if key == "answer_after" else f"set {key}.<name>, not {key}")
            if isinstance(current, dict):
                _merge(current, value)
            else:
                setattr(self, key, value)


def _merge(current: dict, values: dict) -> None:
    """Update `current` with `values` key by key, recursing into tables that both have, so that a nested key (e.g.
    `--set engine.compilation_config.cudagraph_mode=NONE`) replaces only itself."""
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            _merge(current[key], value)
        else:
            current[key] = copy.deepcopy(value)


def model_name(model: str) -> str:
    """The last part of a Hub id or folder; for a folder of the Hugging Face cache, the model it belongs to."""
    path = Path(model)
    return path.parent.parent.name if path.parent.name == "snapshots" else path.name


def _folder(backend: str) -> Path:
    if backend not in BACKENDS:
        raise InputError(f"unknown backend {backend!r}: use one of {', '.join(BACKENDS)}")
    return MODELS if backend == "vllm" else MODELS / "api"


def find_file(model: str, backend: str) -> Path | None:
    """The settings file of a model folder or id: the longest file name in the backend's folder (llm/models/ for
    vllm, llm/models/api/ for api and stub) that is contained in the model's name."""
    folder = _folder(backend)
    name = model_name(model).lower() if model else ""
    matches = [path for path in sorted(folder.glob("*.toml")) if path.stem != "default" and path.stem in name]
    return max(matches, key=lambda path: len(path.stem), default=None)


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise InputError(f"--settings {path}: no such file") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise InputError(f"{path} is not a valid TOML file: {error}") from None


def _override(override: str) -> dict:
    """`KEY=VALUE` parsed as TOML; a VALUE that is not TOML (an unquoted word such as high) is text."""
    key, equals, value = override.partition("=")
    if not equals or not KEY.fullmatch(key):  # the text is not shown: it may hold a credential
        raise InputError("--set: use KEY=VALUE with a dotted settings key, e.g. sampling.max_tokens=8192")
    if value in ("True", "False"):
        value = value.lower()
    try:
        parsed = tomllib.loads(f"{key} = {value}")
    except tomllib.TOMLDecodeError:
        return tomllib.loads(f"{key} = {json.dumps(value)}")
    leaf = parsed
    for part in key.split("."):
        leaf = leaf[part]
    if isinstance(leaf, _DATES):  # a date such as 2026-12-23 stays text, as typed
        return tomllib.loads(f"{key} = {json.dumps(value)}")
    return parsed


def load(model: str, backend: str, file: str | Path | None = None, overrides: Sequence[str] = (), *,
         task: str = "score") -> Settings:
    """The backend's default.toml, then `file` (default: `find_file`), then each `--set KEY=VALUE` override (`--set
    profile.KEY=VALUE` for the profile task only).

    For the profile task, the `[profile]` table of each file applies right after that file, and the one of
    default.toml after the model's own file of the package (`find_file`), whose scoring settings it replaces, but
    before a `file` given by the user, which overrides the package's defaults of both tasks. Sections of the other
    backend are refused.
    """
    if task not in TASKS:
        raise InputError(f"unknown task {task!r}: use one of {', '.join(TASKS)}")
    settings = Settings()
    folder = _folder(backend)
    defaults, own = (_split(_read(path), str(path)) if path else ({}, {})
                     for path in (folder / "default.toml", Path(file) if file else find_file(model, backend)))
    if task != PROFILE:
        order = [defaults[0], own[0]]
    else:  # a file given by the user overrides the profile defaults, the package's model files do not
        order = [*defaults, *own] if file else [defaults[0], own[0], defaults[1], own[1]]
    for values in order:
        settings.update(values)
    for override in overrides:
        values, profile = _split(_override(override), f"--set {override.partition('=')[0]}")
        settings.update(values)
        if task == PROFILE:
            settings.update(profile)
    settings = checked(settings, backend)
    if settings.max_prompt_tokens and task != PROFILE:
        raise InputError("max_prompt_tokens applies to `textprefbench profile` only: set it as "
                         f"{PROFILE}.max_prompt_tokens")
    return settings


def checked(settings: Settings, backend: str) -> Settings:
    """A copy of `settings` as run.json stores it (tuples become lists), with the checks of `load` for `backend`."""
    values, settings = _plain(asdict(settings), "the settings"), Settings()
    settings.update(values)
    other = "api" if backend == "vllm" else "vllm"
    if used := [name for name in _BACKEND_SECTIONS[other] if getattr(settings, name)]:
        raise InputError(f"{', '.join(used)} {'applies' if len(used) == 1 else 'apply'} to the {other} backend only: "
                         f"remove {'it' if len(used) == 1 else 'them'} from the settings of --backend {backend}")
    for section in ("request", "retry_request"):
        fields = getattr(settings, section)
        body = fields["extra_body"] if isinstance(fields.get("extra_body"), dict) else {}
        if found := [key for key in (*fields, *body) if _NOT_REQUEST.fullmatch(key)]:
            raise InputError(f"{', '.join(f'{section}.{key}' for key in found)}: not a request setting: the "
                             "backend sends each prompt itself, to --model at --base-url; remove it")
    if found := [name for name in _names(values, "") if _SECRET.search(name.rpartition(".")[2])]:
        raise InputError(f"{', '.join(found)}: settings are saved in run.json, so they hold no credential: give a "
                         "Hugging Face token with HF_TOKEN, and the name of the variable that holds an endpoint's key "
                         "with --api-key-env")
    for key, reason in _FIXED_SAMPLING.items():
        if key in settings.sampling:
            raise InputError(f"sampling.{key}: {reason}; remove it from the settings")
    return settings


def same(settings: Settings, description: dict) -> bool:
    """Whether a run description (run.json) records `settings`."""
    described = describe(settings)
    return all(description.get(key) == described.get(key) for key in {*asdict(settings), *described} - {"engine"})


def _split(values: dict, where: str) -> tuple[dict, dict]:
    """(the settings, the settings of the profile task) of a parsed file or override; the profile table is checked
    whatever the task, so that a mistake in it shows in every run."""
    values = dict(values)
    profile = values.pop(PROFILE, {})
    if not isinstance(profile, dict):
        raise InputError(f"{where}: {PROFILE} must be a table of settings, such as {PROFILE}.engine.max_model_len")
    if PROFILE in profile:
        raise InputError(f"{where}: {PROFILE} tables do not nest")
    values, profile = _plain(values, where), _plain(profile, f"{where}: {PROFILE}")
    Settings().update(profile)
    return values, profile


def _plain(values: dict, where: str) -> dict:
    """`values` as run.json stores them, so that a run compares equal to its run.json."""
    try:
        return json.loads(json.dumps(values, allow_nan=False))
    except (TypeError, ValueError) as error:  # a date, nan, infinity
        raise InputError(f"{where}: run.json cannot store a value ({error}): quote dates and times, and use finite "
                         "numbers") from None


def _names(values, prefix: str) -> list[str]:
    """The dotted names of every key in `values`, in nested tables and lists too."""
    items = values.items() if isinstance(values, dict) else enumerate(values) if isinstance(values, list) else ()
    names = [(f"{prefix}.{key}" if prefix else str(key), value) for key, value in items]
    return [found for name, value in names for found in (name, *_names(value, name))]


def describe(settings: Settings) -> dict:
    """The settings that define a run; engine options may differ between sessions, so they are kept with those.
    Empty request sections and no prompt limit are left out, so that runs of prefs-bench and earlier profile runs
    keep their identity. Values as run.json stores them."""
    values = asdict(settings)
    del values["engine"]
    for name in ("request", "retry_request", "max_prompt_tokens"):
        if not values[name]:
            del values[name]
    return {**values, "scoring": SCORING_RULE}
