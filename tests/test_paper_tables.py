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


def test_repeated_cf_fits_use_latest_result_for_plot_and_predictions(monkeypatch):
    pytest.importorskip("seaborn")
    from notebooks import plot_cf_scaling_curve as plot

    def rows(dataset, split, *args, **kwargs):
        def row(model, timestamp, value):
            return dict(actual_n=100, fingerprint=(model,), run_order=(timestamp, 0, ""),
                        select=value, report=value, predictions_path=Path(f"{model}-{timestamp}.csv"))

        if split == "validation":
            return [row("a", "1", .9), row("b", "1", .7), row("a", "2", .5)]
        return [row("b", "2", .4), row("b", "1", .8), row("a", "1", .95)]

    monkeypatch.setattr(plot, "_load_split", rows)
    monkeypatch.setattr(plot, "_load_cf_runs_full", rows)
    assert plot._best_by_val("demo", "user_wise_auc", "test") == {100: (.4, False)}
    assert plot._best_cf_paths_per_n("demo", "user_wise_auc", "test") == {100: Path("b-2.csv")}


def test_paper_ties_match_reference_order():
    import numpy as np
    from llms_for_md.utils.user_wise_metrics import paper_argsort

    scores = np.array([.1, .4, .5, .5, .6, .1, .4, .9, .2, .4] * 5)
    expected = [0, 5, 15, 10, 25, 30, 20, 35, 40, 45, 18, 48, 38, 28, 8, 21, 29, 31, 26, 16, 11, 9,
                39, 49, 46, 36, 41, 19, 6, 1, 3, 2, 13, 12, 43, 42, 33, 32, 22, 23, 14, 4, 44, 24, 34,
                27, 7, 17, 47, 37]
    for dtype in (np.float32, np.float64):
        assert paper_argsort(scores.astype(dtype)).tolist() == expected
    assert paper_argsort(np.ones(50)).tolist() == list(range(50))
    rng = np.random.default_rng(42)
    for count in (1, 49, 50, 51):
        for _ in range(50):
            values = rng.integers(10, size=count)
            assert np.array_equal(values[paper_argsort(values)], np.sort(values))


def test_stats_and_predictions_use_matching_prefix(tmp_path):
    from llms_for_md.utils.user_wise_metrics import find_predictions_csv, latest_predictions_csv

    for name in ("001", "002"):
        (tmp_path / f"{name}_eval_stats.json").write_text("{}")
        (tmp_path / f"{name}_predictions.csv").write_text("score,label")
    newest = tmp_path / "002_predictions.csv"
    assert latest_predictions_csv(tmp_path) == newest
    assert find_predictions_csv(tmp_path / "002_eval_stats.json") == newest
    assert find_predictions_csv(tmp_path / "003_eval_stats.json") is None


def test_unversioned_scores_recomputed_when_predictions_available(tmp_path):
    from llms_for_md.utils.user_wise_metrics import load_aggregate_metric

    path = tmp_path / "a_eval_stats.json"
    path.write_text("{}")
    (tmp_path / "a_user_wise_extras.json").write_text('{"user_wise_mrr": {"mean": 0.1}}')
    assert load_aggregate_metric(path, {}, "user_wise_mrr") == 0.1
    (tmp_path / "a_predictions.csv").write_text("user_id,score,label\nu,1,1\nu,0,0\n")
    assert load_aggregate_metric(path, {}, "user_wise_mrr") == 1.0
