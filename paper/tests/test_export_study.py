"""`export_study.py`: a study of the package becomes a results tree that the paper's figure scripts read."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from textprefbench import cli, tune

import export_study
import plot_cf_scaling_curve as scaling
import test_goodreads_eval_golden as golden
from paper_tooling import plotting
from test_experiments import _fixture_dir


def test_study_becomes_a_results_tree(tmp_path, monkeypatch):
    bench, _ = _fixture_dir(tmp_path)
    dataset, study, run, out = golden.DATASET, tmp_path / "study", tmp_path / "run", tmp_path / "results"
    for cap in (60, 150):
        grid = tune.grid("cf", max_interactions=cap)
        for config in grid.configs()[:3]:
            tune.fit(bench, grid, config, dataset, study)
        tune.select(bench, grid, dataset, study, partial=True)
    popularity = tune.grid("popularity")
    tune.fit(bench, popularity, popularity.configs()[0], dataset, study)
    tune.select(bench, popularity, dataset, study)
    data = ["--data", str(bench.root)]
    assert cli.main(["run", *data, "--linked", str(bench.root), "--backend", "stub", "--out", str(run)]) == 0
    monkeypatch.setattr(plotting, "DATASETS", {dataset: ("goodreads_new", "New")})
    monkeypatch.setattr(export_study, "TABLE_CAPS", {"100K": "cf-60", "1M": "cf-150"})
    assert export_study.main([*data, "--study", str(study), "--run", str(run), "--out", str(out)]) == 0

    tree = out / "results/goodreads_new"
    view = scaling.View("user_wise_ndcg_at_10", "test", "interactions")
    sizes, values = scaling.cf_curve(tree, "user_wise_ndcg_at_10", view)
    selected = [json.loads((study / f"cf-{cap}" / dataset / "selected.json").read_text()) for cap in (60, 150)]
    means = [json.loads((study / f"cf-{cap}" / dataset / found["test"]).read_text())["means"]["ndcg@10"]
             for cap, found in zip((60, 150), selected)]
    assert len(sizes) == 2 and values.tolist() == means
    assert scaling.llm_value(tree, "user_wise_auc") is not None  # found without the paper's model name
    folder = tree / "test/all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10"
    frames = plotting.load_predictions(folder, "user_wise_ndcg_at_10")
    assert set(frames) == {"Text", "Interactions", "Popularity", "Text + Interactions"}
    candidates = bench.candidates(dataset, "test")
    for frame in frames.values():
        assert len(frame) == len(candidates) and frame.score.between(0, 1).all()
    lengths = bench.history(dataset, "test").groupby("user_id").size()
    assert frames["Text"].num_profile_interactions.tolist() == lengths[frames["Text"].user_id].tolist()
    bins = pd.read_csv(out / "figure_inputs/validation_popularity.csv")
    assert np.isclose(bins["size"].sum(), bench.candidates(dataset, "train").label.sum())
