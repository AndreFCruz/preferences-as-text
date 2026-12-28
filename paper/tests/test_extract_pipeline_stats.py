"""The stats line of extract_pipeline_stats.py: interaction counts and LLM usage of selected runs."""
import json

import extract_pipeline_stats as stats
from _fakes import write_selection

SEL = "all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10"
LOG = {"dataset": "d", "eval_split": {"splits": {"train": {"interactions_total": 416},
                                                 "test": {"interactions_profile": 12}}}}


def select(root, runs: dict[str, dict], split: str = "test") -> None:
    """A selection folder of `root` with one run per model row."""
    folder = root / split / SEL
    for k, content in enumerate(runs.values()):
        (folder / f"r{k}").mkdir(parents=True)
        (folder / f"r{k}" / "x_eval_stats.json").write_text(json.dumps({"data_details": {}, **content}))
    rows = [(model, f"r{k}", f"r{k}") for k, model in enumerate(runs)]
    write_selection(folder, rows)


def test_runs_without_a_cost_show_their_calls_and_tokens():
    """The package records no prices (total_cost null): a finished run shows its calls and tokens."""
    assert stats.llm_usage({"total_cost": None, "num_api_calls": 98600, "total_prompt_tokens": 1000,
                            "total_completion_tokens": 200}) == (
        "98,600 API calls, 1,000 prompt and 200 completion tokens (cost not recorded)")
    assert stats.llm_usage({"total_cost": 0.0}) == "$0.00 (0 API calls, cached)"


def test_stats_line(tmp_path, capsys):
    mlp = {"classifier_details": {"training_stats": {"n_positive": 1000, "n_negative": 5000}}}
    select(tmp_path, {"LLM (gpt-5)": {"data_details": {"n_eval_samples": 5300}, "api_stats": {"total_cost": 12.5}},
                      "Supervised Tabular (interaction_mlp)": mlp})
    assert stats.stats_line(tmp_path, SEL) == (
        "*Pipeline stats: test eval interactions 5,300; SupTab (interaction_mlp) train interactions: 1,000 positive + "
        "5,000 negative; test LLM (gpt-5) $12.50.*")
    capsys.readouterr()
    assert "no data available" in stats.stats_line(tmp_path, "all-selected-models_sel-auc")
    assert f"no selection directory test/all-selected-models_sel-auc; found {SEL}" in capsys.readouterr().err


def test_cf_train_interactions(tmp_path):
    """A run with a train cap reports its own training pool, one on the whole pool that of the step-0 log, plus the
    profile interactions it folded in (an estimate from the log when it did not record them); a capped run that did
    not record its pool, no count."""
    (tmp_path / "step0").mkdir()
    (tmp_path / "step0" / "log.1.0.out").write_text(json.dumps(LOG))
    step0 = stats.step0_splits(tmp_path)
    capped = {"n_train_interactions": 60, "n_train_interactions_actual": 63}
    for details, expected in ((capped, (63 + 12, True)), ({}, (416 + 12, True)), ({"n_train_users": 30}, None),
                              (capped | {"n_profile_interactions_actual": 9}, (63 + 9, False))):
        assert stats.cf_train_interactions({"data_details": details}, step0) == expected
    select(tmp_path, {"Collaborative Filtering": {"data_details": capped}})
    assert "CF train interactions 75 (estimate" in stats.stats_line(tmp_path, SEL)
