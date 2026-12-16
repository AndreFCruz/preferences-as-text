"""Small tests of the archive interface. No archive or model calls required."""
import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture
def runner():
    script = Path(__file__).resolve().parents[1] / "notebooks" / "reproduce_paper.py"
    spec = importlib.util.spec_from_file_location("reproduce_paper", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tables_only_needs_no_plot_inputs(runner, tmp_path, monkeypatch):
    archive = tmp_path / "paper"
    results = archive / "results"
    results.mkdir(parents=True)
    reference = archive / "reference/paper_tables"
    reference.mkdir(parents=True)
    output = tmp_path / "out"
    commands = []
    for name, count in runner.TABLES.items():
        (reference / name).write_text(" & ".join(["0.500"] * count))

    def run(command, **kwargs):
        commands.append(command)
        assert command[command.index("--results-root") + 1] == results
        assert "--results-only" in command
        target = command[command.index("--output-dir") + 1]
        target.mkdir(parents=True)
        for name, count in runner.TABLES.items():
            (target / name).write_text(" & ".join(["0.500"] * count))

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reproduce_paper.py", "--tables",
                                     "--archive", str(archive), "--output", str(output)])
    runner.main()
    assert [cmd[2].name for cmd in commands] == ["build_ensemble_tables.py"]
    assert not (output / "figures").exists()


@pytest.mark.parametrize("change", ["label", "value", "emphasis"])
def test_table_check_catches_changes(runner, tmp_path, monkeypatch, change):
    monkeypatch.setattr(runner, "TABLES", {"sample.tex": 2})
    reference = tmp_path / "reference/paper_tables"
    output = tmp_path / "tables"
    reference.mkdir(parents=True)
    output.mkdir()
    original = r"Text & \textbf{0.500} & \underline{0.400} \\"
    (reference / "sample.tex").write_text(original)
    changes = {"label": ("Text", "Tags"), "value": ("0.500", "0.499"), "emphasis": ("textbf", "underline")}
    (output / "sample.tex").write_text(original.replace(*changes[change]))
    if change == "label":
        with pytest.raises(ValueError, match="different LaTeX"):
            runner.compare_tables(tmp_path, tmp_path)
    else:
        with pytest.raises(SystemExit, match="1 table cell"):
            runner.compare_tables(tmp_path, tmp_path)
