"""MkDocs hook: generates the command-line reference (cli.md) from the parsers of the package."""
from __future__ import annotations

import argparse
import os

from mkdocs.structure.files import File


def on_files(files, config):
    files.append(File.generated(config, "cli.md", content=command_line()))
    return files


def command_line() -> str:
    """`--help` of every command and of its tasks or steps (`link`, `tune`), at a width of 100 columns."""
    from textprefbench.cli import COMMANDS, build_parser

    os.environ["COLUMNS"] = "100"
    parts = ["# Command line\n", "The `--help` of every command, as `textprefbench COMMAND --help` prints it.\n"]
    for name in COMMANDS:
        command = _subparsers(build_parser(name))[0].choices[name]
        parts.append(f"## {name}\n\n```text\n{command.format_help()}```\n")
        for nested in _subparsers(command):
            for task, parser in nested.choices.items():
                parts.append(f"### {name} {task}\n\n```text\n{parser.format_help()}```\n")
    return "\n".join(parts)


def _subparsers(parser: argparse.ArgumentParser) -> list:
    return [action for action in parser._actions if isinstance(action, argparse._SubParsersAction)]
