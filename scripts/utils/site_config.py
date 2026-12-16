"""Site configuration: every machine-specific setting comes from an ``LLMS_FOR_MD_*`` environment variable.

Paths
    LLMS_FOR_MD_REPO_ROOT            checkout that holds ``scripts/`` (default: this checkout)
    LLMS_FOR_MD_DATA_DIR             profiles, tags, eval points, training pairs (script default: ``<checkout>/data``)
    LLMS_FOR_MD_RESULTS_DIR          run directories (script default: ``<checkout>/results``)
    LLMS_FOR_MD_DB_DIR               directory that holds ``amazon/amazon.db`` and ``goodreads/goodreads.db``
    LLMS_FOR_MD_LOGS_DIR             scheduler log files (default: next to each run's results)

HTCondor (all optional; an unset variable leaves the setting out of the submit description)
    LLMS_FOR_MD_CONDOR_ENVIRONMENT        environment string passed to every job, e.g. ``PATH=... LD_LIBRARY_PATH=...``
    LLMS_FOR_MD_CONDOR_NOTIFY_USER        e-mail address for error notifications
    LLMS_FOR_MD_CONDOR_EXCLUDED_NODES     comma-separated node names that jobs must avoid
    LLMS_FOR_MD_CONDOR_CONCURRENCY_LIMITS value of the ``concurrency_limits`` submit command

Job files under ``scripts/jobs/`` refer to the path variables as ``${LLMS_FOR_MD_...}``. :func:`load_job_file`
expands them and fails on a variable that is not set (only ``LLMS_FOR_MD_REPO_ROOT`` has a default), so a job never
runs with a path that was not chosen. ``site.example.env`` at the repository root lists all variables; the submit
script loads a ``.env`` file from the repository root if there is one.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

PREFIX = "LLMS_FOR_MD_"
CHECKOUT_ROOT = Path(__file__).resolve().parents[2]
_PLACEHOLDER = re.compile(r"\$\{(" + PREFIX + r"[A-Z0-9_]+)\}")


class UnsetSiteVariableError(KeyError):
    """A job file refers to a site variable that is not set."""


def get(name: str, default: str | None = None) -> str | None:
    """Value of the site variable ``name`` (with or without the ``LLMS_FOR_MD_`` prefix); empty counts as unset."""
    full_name = name if name.startswith(PREFIX) else PREFIX + name
    value = os.environ.get(full_name, "").strip()
    return value or default


def get_list(name: str) -> tuple[str, ...]:
    """A comma-separated site variable as a tuple (deduplicated, order kept)."""
    items = [item.strip() for item in (get(name) or "").split(",")]
    return tuple(dict.fromkeys(item for item in items if item))


def repo_root() -> Path:
    return Path(get("REPO_ROOT", CHECKOUT_ROOT.as_posix())).expanduser()


def data_dir() -> Path:
    return Path(get("DATA_DIR", (CHECKOUT_ROOT / "data").as_posix())).expanduser()


def results_dir() -> Path:
    return Path(get("RESULTS_DIR", (CHECKOUT_ROOT / "results").as_posix())).expanduser()


def logs_dir() -> Path | None:
    value = get("LOGS_DIR")
    return Path(value).expanduser() if value else None


def expand(value: str, *, source: Any = None) -> str:
    """Replace every ``${LLMS_FOR_MD_X}`` in ``value``; raise :class:`UnsetSiteVariableError` if one is not set."""
    def _replace(match: re.Match) -> str:
        name = match.group(1)
        resolved = repo_root().as_posix() if name == PREFIX + "REPO_ROOT" else get(name)
        if resolved is None:
            where = f" (in {source})" if source else ""
            raise UnsetSiteVariableError(
                f"Site variable {name} is not set{where}. Set it in the environment or in a .env file at the "
                "repository root; site.example.env lists all variables."
            )
        return resolved

    return _PLACEHOLDER.sub(_replace, value)


def expand_all(obj: Any, *, source: Any = None) -> Any:
    """:func:`expand` applied to every string value of a JSON-like object (keys are left alone)."""
    if isinstance(obj, str):
        return expand(obj, source=source)
    if isinstance(obj, list):
        return [expand_all(item, source=source) for item in obj]
    if isinstance(obj, dict):
        return {key: expand_all(item, source=source) for key, item in obj.items()}
    return obj


def load_job_file(path: str | Path) -> dict | list:
    """Load a job file (JSON) and expand its site variables. Fails on an unset variable."""
    with open(path, "r") as fh:
        return expand_all(json.load(fh), source=Path(path).name)
