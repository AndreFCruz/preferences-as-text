"""Helpers shared by the paper's entry points (paper/scripts/): options, logging, exit codes, hashes and file names."""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
import sys
from argparse import Action, ArgumentParser, Namespace, RawDescriptionHelpFormatter
from pathlib import Path

from textprefbench.errors import Incomplete, RunStopped, TextPrefBenchError

from paper_tooling.pipeline import site_config

logger = logging.getLogger(__name__)
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def script_parser(doc: str, dataset_dir: str | None = "dataset directory of build_dataset.py", *,
                  dataset: str = "goodreads_fantasy_paranormal", split: bool = False) -> ArgumentParser:
    """A script's parser: the first paragraph of `doc` as description and, unless `dataset_dir` (its help) is None,
    --dataset-dir and --dataset (help example `dataset`); `split` adds --split."""
    parser = ArgumentParser(description=doc.split("\n\n")[0], formatter_class=RawDescriptionHelpFormatter)
    if dataset_dir is not None:
        parser.add_argument("--dataset-dir", type=Path, required=True, help=dataset_dir)
        parser.add_argument("--dataset", required=True, help=f"dataset name, e.g. {dataset}")
    if split:
        parser.add_argument("--split", required=True, choices=("train", "test"),
                            help="train: the paper's validation users; test: its test users")
    return parser


def add_job_options(parser: ArgumentParser, *, log_level: str | None = "INFO") -> None:
    """--log-level (default `log_level`; None: none) and the scheduler's --results-dir (which the submitter always
    passes)."""
    if log_level is not None:
        parser.add_argument("--log-level", default=log_level, choices=LOG_LEVELS)
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="job folder of paper/scripts/submit_htcondor_jobs.py (its scheduler logs hold the output)")


def basic_logging(args: Namespace) -> None:
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")


class KeyValueAction(Action):
    """argparse action for repeated `--flag KEY=VALUE` options into one dict; values are Python literals when they
    parse as one (int, float, bool, list, dict, ...), else strings."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=None, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        key, sep, val_str = values.partition("=")
        if not sep:
            parser.error(f"{option_string} expects KEY=VALUE (got: {values!r})")
        try:
            val = ast.literal_eval(val_str)
        except (ValueError, SyntaxError):
            val = val_str
        current = getattr(namespace, self.dest, None)
        if current is None:
            current = {}
        current[key] = val
        setattr(namespace, self.dest, current)


def hash_dict(d: dict) -> str:
    """8 hex digits of the SHAKE-256 digest of `d` as sorted-key JSON (job hashes, db_hash, user_ids_hash)."""
    return hashlib.shake_256(json.dumps(d, sort_keys=True).encode()).hexdigest(4)


def load_dotenv() -> None:
    """Load the checkout's .env (API keys of the LLM gateway), if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv as load
        path = site_config.repo_root() / ".env"
    except (ModuleNotFoundError, site_config.UnsetSiteVariableError):
        return
    if not load(path):
        logger.warning("nothing read from %s: API keys come from the environment only", path)


def failed(error: Exception) -> int:
    """For a script's `except (TextPrefBenchError, OSError)`: print the error in one line and return the exit code of
    the textprefbench command, 3 if a rerun resumes (Incomplete, RunStopped: e.g. a full disk), 2 for another input
    error, 74 for a failed system call such as EIO. An OSError with no errno (a library's) is raised again."""
    if isinstance(error, TextPrefBenchError):
        print(f"error: {error}", file=sys.stderr)
        return 3 if isinstance(error, (Incomplete, RunStopped)) else 2
    if not isinstance(error, OSError) or not error.errno:
        raise error
    print(f"error: system error: {error}; fix its cause and rerun the command", file=sys.stderr)
    return 74


def sanitize_name(name: str, *, omit_org: bool = False) -> str:
    """`name` lower-cased with runs of other characters than letters and digits as one "_" (for file names);
    `omit_org` drops an organisation prefix ("org/model", "org--model")."""
    if omit_org:
        if "/" in name:
            name = name.split("/")[-1]
        if "--" in name:
            name = name.split("--")[-1]
    sanitized = re.sub(r"[^a-zA-Z0-9]", "_", name.lower())
    return re.sub(r"_+", "_", sanitized).strip("_")
