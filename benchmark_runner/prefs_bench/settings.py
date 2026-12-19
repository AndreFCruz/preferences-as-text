"""Per-model settings: how to switch reasoning on, where the answer starts, sampling and vLLM options.

`models/default.toml` applies to every model. A file there whose name occurs in the model's name adds to it, and
`--set section.key=value` overrides both. A new model therefore needs no code, and often no file.
"""
import json
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

MODELS = Path(__file__).parent / "models"


class InputError(ValueError):
    """A mistake in what the user gave us; the command line shows only its message."""


@dataclass
class Settings:
    answer_after: str = ""  # the answer is the text after its last occurrence; "" reads the whole reply
    template: dict = field(default_factory=dict)  # arguments of the chat template, such as the reasoning effort
    sampling: dict = field(default_factory=dict)  # vLLM SamplingParams; the model's generation config fills the rest
    engine: dict = field(default_factory=dict)  # vLLM LLM(...) arguments

    def update(self, values: dict) -> None:
        for key, value in values.items():
            if key not in asdict(self):
                raise InputError(f"unknown setting {key!r}: use one of {', '.join(asdict(self))}")
            current = getattr(self, key)
            if not isinstance(value, type(current)):
                raise InputError(f"{key} must be text" if key == "answer_after" else f"set {key}.<name>, not {key}")
            if isinstance(current, dict):
                current.update(value)
            else:
                setattr(self, key, value)


def model_name(model: str) -> str:
    """The last part of a Hub id or folder; for a folder of the Hugging Face cache, the model it belongs to."""
    path = Path(model)
    return path.parent.parent.name if path.parent.name == "snapshots" else path.name


def find_file(model: str) -> Path | None:
    """The settings file of a model folder or Hub id: the longest file name contained in the model's name."""
    name = model_name(model).lower()
    matches = [path for path in MODELS.glob("*.toml") if path.stem != "default" and path.stem in name]
    return max(matches, key=lambda path: len(path.stem), default=None)


def load(model: str, file: str | None = None, overrides: list[str] = ()) -> Settings:
    settings = Settings()
    for path in (MODELS / "default.toml", Path(file) if file else find_file(model)):
        if path:
            settings.update(tomllib.loads(path.read_text()))
    for override in overrides:
        key, equals, value = override.partition("=")
        if not equals or not re.fullmatch(r"[\w-]+(\.[\w-]+)*", key, re.ASCII):
            raise InputError(f"--set {override}: use KEY=VALUE, e.g. sampling.max_tokens=8192")
        if value in ("True", "False"):
            value = value.lower()
        try:
            values = tomllib.loads(f"{key} = {value}")
        except tomllib.TOMLDecodeError:  # an unquoted string, e.g. template.reasoning_effort=high
            values = tomllib.loads(f"{key} = {json.dumps(value)}")
        settings.update(values)
    return settings
