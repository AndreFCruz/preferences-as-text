"""scripts/results/summarize_best_results.py: which run it selects on validation, its test match, the results it leaves
out or refuses, the table and the selection folders."""
from __future__ import annotations

import json
import os
import sys

import pytest

import summarize_best_results as summarize
from paper_tooling.results import selected_models_dirname, selected_runs

CF, MLP, RANDOM = "CollaborativeFilteringClassifier", "SupervisedTabularClassifier", "RandomClassifier"
V, T = "validation", "test"


@pytest.fixture
def results(tmp_path):
    """`save(class, split, auc, prefix, data=..., **classifier_details)` writes a run folder `<split>/<prefix>`;
    `save.root` is the results folder."""
    def save(name, split, auc, prefix="2026-01-01", *, data=None, **details):
        folder = tmp_path / split / prefix
        folder.mkdir(parents=True)
        path = folder / f"{prefix}_eval_stats.json"
        path.write_text(json.dumps({
            "classifier_details": {"class_name": name, **details}, "eval_split": split, "results_file_prefix": prefix,
            "eval_metrics": {} if auc is None else {"user_wise_auc": auc},
            "data_details": {"db_hash": "a", "user_ids_hash": split, "n_eval_samples": 100, **(data or {})}}))
        return path

    save.root = tmp_path
    return save


def mlp(results, split, auc, pairs, prefix, vocabulary=100, **details):
    results(MLP, split, auc, prefix, **{"scoring_function": "interaction_mlp", "train_pairs": f"/x/{pairs}",
                                        "vocabulary_size": vocabulary, "hidden_layer_sizes": [64], **details})


def cf(results, split, auc, prefix, factors=50, data=None):
    results(CF, split, auc, prefix, data=data, model_kwargs={"factors": factors, "alpha": 1.0})


def best(results, metric="user_wise_auc") -> dict:
    """model -> (validation run folder, test run folder)."""
    rows = summarize.find_best_results(summarize.one_data_set(summarize.discover_results(results.root)), metric)
    return {row["model"]: tuple(row[split] and row[split].path.parent.name for split in (V, T)) for row in rows}


def run_main(monkeypatch, results, *args):
    monkeypatch.setattr(sys, "argv", ["summarize_best_results.py", "--results-dir", str(results.root), *args])
    summarize.main()


def test_the_best_validation_configuration_and_its_test_run(results):
    """The latest run of a configuration counts; the test run is that of the configuration, whatever its score."""
    cf(results, V, 0.9, "v1", factors=50)
    cf(results, V, 0.6, "v2", factors=50)
    cf(results, V, 0.7, "v3", factors=100)
    cf(results, T, 0.8, "t1", factors=50)
    cf(results, T, 0.5, "t2", factors=100)
    assert best(results) == {"Collaborative Filtering": ("v3", "t2")}


def test_train_caps_are_configurations(results):
    cf(results, V, 0.7, "v1", data={"n_train_interactions": 1000})
    cf(results, V, 0.6, "v2", data={"n_train_interactions": 2000})
    (row,) = summarize.find_best_results(summarize.discover_results(results.root), "user_wise_auc")
    assert row["n_configs"] == 2 and row["config"] == "factors=50, alpha=1.0, train_inter=1000"


@pytest.mark.parametrize("validation, test, matched", [
    ({}, {}, True),
    ({"pairs": "val_pairs_5x_profile-only.pkl"}, {"pairs": "val_pairs_5x.pkl"}, True),
    ({"pairs": "val_pairs_5x_profile-only.pkl"}, {"pairs": "val_test_pairs_5x.pkl"}, True),
    ({"vocabulary": 9393}, {"vocabulary": 7159}, True),  # tags that are not clustered: other sizes per split
    ({"pairs": "val_pairs_5x.pkl"}, {"pairs": "val_pairs_10x.pkl"}, False),
    ({}, {"alpha": 0.1}, False),
])
def test_mlp_configurations_match_across_splits(results, validation, test, matched):
    for split, details in ((V, validation), (T, test)):
        mlp(results, split, 0.7, **{"pairs": "val_pairs_5x.pkl", "prefix": split, **details})
    assert best(results) == {"Supervised Tabular (interaction_mlp)": (V, T if matched else None)}


def test_mlp_prefers_the_test_run_on_all_profiles(results):
    mlp(results, V, 0.7, "val_pairs_5x_profile-only.pkl", "v")
    mlp(results, T, 0.6, "val_pairs_5x.pkl", "t1")
    mlp(results, T, 0.5, "val_test_pairs_5x.pkl", "t2")
    assert best(results) == {"Supervised Tabular (interaction_mlp)": ("v", "t2")}


def test_the_next_best_configuration_with_a_test_run(results, capsys):
    for prefix, auc, ratio in (("v1", 0.8, 50), ("v2", 0.79, 40), ("v3", 0.7, 5)):
        mlp(results, V, auc, f"val_pairs_{ratio}x_profile-only.pkl", prefix)
    mlp(results, T, 0.6, "val_pairs_5x.pkl", "t")
    assert best(results) == {"Supervised Tabular (interaction_mlp)": ("v3", "t")}
    assert "falling back to next-best" in capsys.readouterr().err


def test_results_of_the_tag_read_their_training_pairs_key(results):
    """Result files written before the unified code name the pairs train_eval_points_path."""
    mlp(results, V, 0.7, "val_pairs_5x.pkl", "v")
    mlp(results, T, 0.6, None, "t", train_pairs=None, train_eval_points_path="/old/val_pairs_5x.pkl")
    assert best(results) == {"Supervised Tabular (interaction_mlp)": ("v", "t")}


def test_test_scores_never_choose(results):
    """One test-only configuration is shown (marked); of several, none is chosen by its test score."""
    cf(results, T, 0.5, "t1", factors=2)
    assert best(results) == {"Collaborative Filtering *": (None, "t1")}
    cf(results, T, 0.6, "t2", factors=3)
    with pytest.raises(ValueError, match="2 test configurations and no validation results"):
        best(results)


def test_configurations_without_the_metric(results):
    """A model's only configuration needs no ranking; several without the metric are not ranked."""
    cf(results, V, 0.5, "v1", factors=2)
    assert best(results, "user_wise_ndcg_at_10") == {"Collaborative Filtering": ("v1", None)}
    cf(results, V, 0.6, "v2", factors=3)
    with pytest.raises(ValueError, match="2 of the 2 validation configurations .* have no user_wise_ndcg_at_10"):
        best(results, "user_wise_ndcg_at_10")


def test_results_on_other_data_are_dropped(results, capsys):
    """Of several evaluation data sets in a split the most recent counts, with a warning."""
    results(RANDOM, V, 0.9, "2026-01-01", data={"db_hash": "old"})
    results(RANDOM, V, 0.5, "2026-02-01")
    assert best(results) == {"Random": ("2026-02-01", None)}
    assert "dropped 1 results on other data" in capsys.readouterr().err


@pytest.mark.parametrize("damage", ["json", "file"])
def test_results_it_cannot_read_stop_the_selection(results, damage):
    """Left out, a result would look like an experiment that was not run."""
    path = results(RANDOM, V, 0.5)
    if damage == "json":
        path.write_text("[]")
    elif os.geteuid() == 0:
        pytest.skip("root reads any file")
    else:
        path.chmod(0)
    with pytest.raises(ValueError, match="cannot read 1 results"):
        summarize.discover_results(results.root)


def test_stratified_auc(tmp_path):
    """Each profile-length stratum weighs the same; users with 80 or more profile interactions are left out."""
    rows = [("a", 1, .9, 10), ("a", 0, .1, 10), ("b", 1, .9, 11), ("b", 0, .1, 11), ("c", 1, .1, 50),
            ("c", 0, .9, 50), ("d", 1, .1, 200), ("d", 0, .9, 200)]
    path = tmp_path / "predictions.csv"
    path.write_text("\n".join(["user_id,label,score,num_profile_interactions",
                               *(",".join(map(str, row)) for row in rows)]))
    assert summarize.stratified_auc(path, n_bins=2) == 0.5
    assert summarize.stratified_auc(path, n_bins=1) == pytest.approx(2 / 3)
    assert summarize.stratified_auc(None) is None


def test_table_and_selection_folders(results, monkeypatch, capsys):
    """The table (best validation score first), the links and SUMMARY.md that the figures read; a dry run changes
    nothing, and a new selection replaces the old links."""
    results(RANDOM, V, 0.5, "random")
    cf(results, V, 0.7, "cf1", factors=1)
    cf(results, V, 0.8, "cf2", factors=2)
    cf(results, T, 0.6, "cf1", factors=1)
    args = ("--metric", "user_wise_auc", "--update-symlinks", "--symlinks-dir", "sel")
    run_main(monkeypatch, results, *args, "--dry-run")
    assert not (results.root / V / "sel_sel-auc").exists()
    only_1 = ("--config-filter", f"{CF}:factors=1")
    run_main(monkeypatch, results, *args, *only_1, "--show-config")
    out = capsys.readouterr().out
    assert out.index("Collaborative Filtering") < out.index("Random") and "factors=1, alpha=1.0" in out
    folder = results.root / V / "sel_sel-auc"
    assert selected_runs(folder) == {"Collaborative Filtering": folder / "cf1", "Random": folder / "random"}
    assert selected_runs(results.root / T / "sel_sel-auc") == {
        "Collaborative Filtering": results.root / T / "sel_sel-auc" / "cf1"}
    assert f"**Config filters**: `{only_1[1]}`" in (folder / "SUMMARY.md").read_text()
    run_main(monkeypatch, results, "--metric", "user_wise_auc", "--update-symlinks", "--symlinks-dir", "sel",
             "--config-filter", f"{CF}:factors=2")
    assert sorted(path.name for path in folder.iterdir()) == ["SUMMARY.md", "cf2", "random"]


@pytest.mark.parametrize("args, message", [
    (("--config-filter", "factors=1"), "takes CLASS_NAME:field=value"),
    (("--config-filter", f"{RANDOM}:seed=1"), "no results in .* after the config filters"),
    (("--symlinks-dir", "x_sel-mrr"), "names another selection metric"),
])
def test_refused_arguments(results, monkeypatch, args, message):
    results(RANDOM, V, 0.5)
    with pytest.raises(SystemExit, match=message):
        run_main(monkeypatch, results, *args)


@pytest.mark.parametrize("base, metric, expected", [
    ("all-selected-models", "user_wise_auc", "all-selected-models_sel-auc"),
    ("all-selected-models_sel-mrr", "user_wise_mrr", "all-selected-models_sel-mrr"),
])
def test_selected_models_dirname(base, metric, expected):
    assert selected_models_dirname(base, metric) == expected
