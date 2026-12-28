"""The README, the documentation (docs/) and the root README: examples that run, links that lead somewhere."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parent
DOCS = ROOT / "docs"
README = PACKAGE / "README.md"
PAGES = [ROOT / "README.md", README, ROOT / "site/README.md", *sorted(DOCS.rglob("*.md"))]
SITE = "https://andrefcruz.github.io/preferences-as-text/textprefbench/"
REPOSITORY = re.compile(r"https://github\.com/AndreFCruz/preferences-as-text/(?:blob|tree)/main/([^)#\s]+)")


@pytest.mark.parametrize("page", [README, DOCS / "predictions.md"], ids=lambda path: path.name)
def test_own_scores_example_runs_and_keeps_labels_from_the_model(page, fake_benchmark, monkeypatch):
    blocks = [block.split("```", 1)[0] for block in page.read_text(encoding="utf-8").split("```python\n")[1:]]
    (block,) = [b for b in blocks if "textprefbench.evaluate(" in b]
    seen = []

    def my_model(pairs):
        seen.append(list(pairs.columns))
        return np.arange(len(pairs), dtype=float)

    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(fake_benchmark))
    namespace = {"my_model": my_model}
    exec(compile(block.replace("amazon_movies_tv", "amazon_x"), str(page), "exec"), namespace)
    assert seen == [["user_id", "item_id"]]  # the model never sees the labels
    per_user, means = namespace["per_user"], namespace["means"]
    assert len(per_user) == namespace["candidates"].user_id.nunique() and means


def test_links_into_the_site_and_the_repository_exist():
    """What a strict MkDocs build does not check: links to the site from the READMEs, and links to files on GitHub."""
    broken = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for path in re.findall(re.escape(SITE) + r"([\w/-]*)", text):
            name = path.strip("/")
            if name not in ("", "cli") and not any((DOCS / f"{name}{end}").is_file() for end in (".md", "/index.md")):
                broken.append(f"{page.relative_to(ROOT)}: {SITE}{path}")
        targets = [ROOT / path for path in REPOSITORY.findall(text)]
        if page.name == "README.md":  # not a page of the site
            targets += [page.parent / path for path in re.findall(r"\]\((?!https?:)([^)#\s]+)", text)]
        broken += [f"{page.relative_to(ROOT)}: {path}" for path in targets if not path.exists()]
    assert not broken, broken


def test_guides_do_not_name_the_paper(monkeypatch):
    """The guides, the PyPI page and the help of the commands describe the package. The paper is named in docs/paper/,
    on the welcome page and in development.md (the folder paper/ and its tests); elsewhere only as a link."""
    from textprefbench.cli import COMMANDS, build_parser

    named = re.compile(r"paper|arxiv", re.IGNORECASE)
    found = [f"{path.name}:{number}" for path in [README, *sorted(DOCS.glob("*.md"))]
             if path.name not in ("index.md", "development.md")
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if named.search(re.sub(r"\[[^]]*\]\([^)]*\)", "", line))]
    monkeypatch.setenv("COLUMNS", "100")  # as the command-line reference is generated
    for name in COMMANDS:
        top = next(a for a in build_parser(name)._actions if isinstance(a, argparse._SubParsersAction))
        command = top.choices[name]
        parsers = [(name, command)] + [(f"{name} {task}", parser) for action in command._actions
                                       if isinstance(action, argparse._SubParsersAction)
                                       for task, parser in action.choices.items()]
        found += [f"{label} --help" for label, parser in parsers if named.search(parser.format_help())]
    assert not found, found
