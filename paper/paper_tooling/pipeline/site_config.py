"""Site configuration: every machine-specific setting comes from an ``PAPER_*`` environment variable.

Paths
    PAPER_REPO_ROOT            checkout of the repository (default: see :func:`repo_root`)
    PAPER_DATA_DIR             profiles, tags, eval points, training pairs (no default)
    PAPER_RESULTS_DIR          run directories (script default: ``<checkout>/results``)
    PAPER_DB_DIR               directory that holds ``amazon/amazon.db`` and ``goodreads/goodreads.db``
    PAPER_LOGS_DIR             scheduler log files (default: next to each run's results)

HTCondor (all optional; an unset variable leaves the setting out of the submit description)
    PAPER_CONDOR_ENVIRONMENT        environment string passed to every job, e.g. ``PATH=... LD_LIBRARY_PATH=...``
    PAPER_CONDOR_NOTIFY_USER        e-mail address for error notifications
    PAPER_CONDOR_EXCLUDED_NODES     comma-separated node names that jobs must avoid
    PAPER_CONDOR_CONCURRENCY_LIMITS value of the ``concurrency_limits`` submit command

Job files under ``paper/scripts/jobs/`` refer to the path variables as ``${PAPER_...}``; :func:`load_job_file` fills
them in. ``paper/site.example.env`` lists all variables; the scripts load a ``.env`` file from the repository root if
there is one.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

PREFIX = "PAPER_"


class UnsetSiteVariableError(KeyError):
    """A path is needed whose site variable is not set."""


def get(name: str, default: str | None = None) -> str | None:
    """Value of the site variable ``PAPER_<name>``; empty counts as unset."""
    return os.environ.get(PREFIX + name, "").strip() or default


def repo_root() -> Path:
    """``PAPER_REPO_ROOT``, else the checkout this package was imported from or, for an installed copy, the one
    that holds the working directory."""
    if value := get("REPO_ROOT"):
        return Path(value).expanduser()
    cwd = Path.cwd()
    for folder in (Path(__file__).resolve().parents[3], cwd, *cwd.parents):
        if (folder / "paper" / "scripts" / "submit_htcondor_jobs.py").is_file():
            return folder
    raise UnsetSiteVariableError(f"Site variable {PREFIX}REPO_ROOT is not set and {cwd} is not in a checkout of the "
                                 "repository: run from inside the checkout, or set the variable to it.")


def results_dir() -> Path:
    value = get("RESULTS_DIR")
    return Path(value).expanduser() if value else repo_root() / "results"


def load_job_file(path: str | Path) -> dict | list:
    """Load a job file (JSON) with every ``${PAPER_X}`` replaced by its value; an unset variable (only the
    repository root has a default) is an :class:`UnsetSiteVariableError`, so no job runs with a path not chosen."""
    def value(match: re.Match) -> str:
        name = match.group(1)
        found = repo_root().as_posix() if name == "REPO_ROOT" else get(name)
        if found is None:
            raise UnsetSiteVariableError(
                f"Site variable {PREFIX}{name} is not set (in {Path(path).name}). Set it in the environment or in a "
                ".env file at the repository root; paper/site.example.env lists all variables.")
        return json.dumps(found)[1:-1]

    return json.loads(re.sub(r"\$\{" + PREFIX + r"([A-Z0-9_]+)\}", value, Path(path).read_text()))
