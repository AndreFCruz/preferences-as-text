"""`paper_tooling.pipeline.site_config` never defaults into an installed copy of the package (site-packages). Also: the
paper's requirements install textprefbench, which paper_tooling imports, from its folder."""
from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

import pytest

from paper_tooling.pipeline import commons, site_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def installed(monkeypatch, tmp_path) -> Path:
    """site_config as imported from site-packages, with no site variable set and an empty working directory."""
    for name in ("REPO_ROOT", "RESULTS_DIR"):
        monkeypatch.delenv(site_config.PREFIX + name, raising=False)
    monkeypatch.setattr(site_config, "__file__", str(tmp_path / "site-packages/paper_tooling/pipeline/site_config.py"))
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    return tmp_path


def test_the_default_checkout_is_the_source_tree(monkeypatch, tmp_path):
    monkeypatch.delenv("PAPER_REPO_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert site_config.repo_root() == ROOT


def test_an_installed_copy_outside_a_checkout_has_no_default(installed):
    for path in (site_config.repo_root, site_config.results_dir):
        with pytest.raises(site_config.UnsetSiteVariableError, match="PAPER_REPO_ROOT is not set"):
            path()
    commons.load_dotenv()  # no error: the keys come from the environment


def test_an_installed_copy_uses_the_working_directory_or_the_variables(installed, monkeypatch):
    monkeypatch.chdir(ROOT / "paper" / "paper_tooling")
    assert (site_config.repo_root(), site_config.results_dir()) == (ROOT, ROOT / "results")
    monkeypatch.setenv("PAPER_REPO_ROOT", "/opt/code")
    assert (site_config.repo_root(), site_config.results_dir()) == (Path("/opt/code"), Path("/opt/code/results"))
    monkeypatch.setenv("PAPER_RESULTS_DIR", "/srv/results")
    assert site_config.results_dir() == Path("/srv/results")


def test_load_dotenv_reads_the_checkouts_file(installed, monkeypatch):
    monkeypatch.setenv("PAPER_REPO_ROOT", str(installed))
    (installed / ".env").write_text("TPB_PROBE_KEY=from-the-checkout\n")
    commons.load_dotenv()
    assert os.environ.pop("TPB_PROBE_KEY") == "from-the-checkout"


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].strip().lower().replace("_", "-")


def test_the_paper_requirements_install_textprefbench_at_the_pins():
    """`pip install -r paper/requirements/paper.txt` then `pip install --no-deps ./paper` needs textprefbench, which
    paper_tooling imports; its dependencies (core, baselines, link) are all pinned."""
    lines = [line.strip() for line in (ROOT / "paper" / "requirements" / "paper.txt").read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    local = [line for line in lines if line.startswith("./textprefbench")]
    assert local == ["./textprefbench[baselines,link]"]
    pins = {_name(line): line for line in lines if "==" in line}
    project = tomllib.loads((ROOT / "textprefbench" / "pyproject.toml").read_text())["project"]
    needed = project["dependencies"] + project["optional-dependencies"]["baselines"] + \
        project["optional-dependencies"]["link"]
    assert sorted(_name(req) for req in needed if _name(req) not in pins) == []


def test_textprefbench_is_installed_from_its_folder_only():
    """The paper and documentation must use the version of textprefbench in the same checkout."""
    project = tomllib.loads((ROOT / "paper" / "pyproject.toml").read_text())["project"]
    declared = project["dependencies"] + [req for reqs in project.get("optional-dependencies", {}).values()
                                          for req in reqs]
    assert "dependencies" not in project.get("dynamic", []) and declared
    assert [req for req in declared if _name(req) == "textprefbench"] == []
    named = {path.name: [line.split("#")[0].strip() for line in path.read_text().splitlines()
                         if "textprefbench" in line.split("#")[0]]
             for path in (*(ROOT / "paper" / "requirements").glob("*.txt"), ROOT / "docs" / "requirements.txt")}
    assert {name for name, lines in named.items() if lines} == {"requirements.txt", "full.txt", "light.txt",
                                                                "paper.txt"}
    assert all(line == "./textprefbench" or line.startswith("./textprefbench[") for lines in named.values()
               for line in lines), named
