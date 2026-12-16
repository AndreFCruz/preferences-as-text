"""Goodreads-specific CLI helpers and defaults for scripts in ``scripts/``.

The shared functionality (baseline resolution, name sanitization, etc.) lives in
``utils.commons``. This module focuses on the bits that are unique to the
Goodreads dataset while reusing the shared parser builder to keep the CLI
surface consistent with other datasets.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from .commons import build_shared_arg_parser
from . import site_config

# Goodreads DEFAULTs
GOODREADS_USERS_TABLE = None
GOODREADS_BOOKS_TABLE = "books"
GOODREADS_AUTHORS_TABLE = "book_authors"

GOODREADS_RESULTS_DIR = site_config.results_dir() / "goodreads"
GOODREADS_USER_PROFILES_DIR = site_config.data_dir() / "goodreads" / "user_profiles"
GOODREADS_EVAL_POINTS_DIR = site_config.data_dir() / "goodreads" / "eval_points"


def parse_db_path(path_str: str) -> Path:
    """Convert the ``--db-path`` CLI argument into a :class:`~pathlib.Path` (site variables are expanded)."""
    return Path(site_config.expand(path_str)).expanduser()


def setup_goodreads_arg_parser() -> ArgumentParser:
    """Create a command line parser for Goodreads evaluation scripts.

    Returns
    -------
    argparse.ArgumentParser
        Parser with the shared CLI options plus Goodreads-specific arguments.
    """
    parser = build_shared_arg_parser(
        description="Goodreads evaluation script",
        parse_db_path=parse_db_path,
        default_results_dir=GOODREADS_RESULTS_DIR,
        db_path_help=(
            "Path to the Goodreads SQLite database."
        ),
    )

    parser.add_argument(
        "--interactions-table",
        type=str,
        required=True,
        help="Name of the interactions table in the Goodreads database",
    )
    parser.add_argument(
        "--users-table",
        type=str,
        default=GOODREADS_USERS_TABLE,
        help=f"Name of the users table (default: {GOODREADS_USERS_TABLE})",
    )
    parser.add_argument(
        "--books-table",
        type=str,
        default=GOODREADS_BOOKS_TABLE,
        help=f"Name of the books table (default: {GOODREADS_BOOKS_TABLE})",
    )
    parser.add_argument(
        "--authors-table",
        type=str,
        default=GOODREADS_AUTHORS_TABLE,
        help=f"Name of the authors table (default: {GOODREADS_AUTHORS_TABLE})",
    )
    return parser


__all__ = [
    "GOODREADS_USERS_TABLE",
    "GOODREADS_BOOKS_TABLE",
    "GOODREADS_AUTHORS_TABLE",
    "GOODREADS_RESULTS_DIR",
    "GOODREADS_USER_PROFILES_DIR",
    "GOODREADS_EVAL_POINTS_DIR",
    "parse_db_path",
    "setup_goodreads_arg_parser",
]
