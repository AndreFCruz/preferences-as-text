"""The package's tuning grids (textprefbench.tune) and item-tag defaults are the paper's: the CF and MLP grids of the
job files under paper/scripts/jobs/ for every dataset, and the defaults of generate_item_tags.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from textprefbench import tags, tune

import generate_item_tags
from submit_htcondor_jobs import expand_grid

JOBS = Path(__file__).resolve().parents[1] / "scripts" / "jobs"
# The training caps of the scaling figures
PAPER_CAPS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000)
FOLDERS = sorted(path for path in JOBS.iterdir() if path.is_dir())


def job(folder: Path, pattern: str) -> dict:
    found = sorted(folder.glob(pattern))
    assert len(found) == 1, (folder.name, pattern, found)
    return json.loads(found[0].read_text())


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda path: path.name)
def test_cf_grid_is_the_job_files(folder):
    found = job(folder, "3-*CF_grid-search_*.json")
    assert found["split"] == "train" and found["n_train_interactions"] == list(PAPER_CAPS)
    points = {(p["factors"], p["regularization"], p["alpha"], p["iterations"]) for p in expand_grid(found["param"])}
    package = {tuple(c.values[k] for k in ("factors", "regularization", "alpha", "iterations"))
               for c in tune.grid("cf").configs()}
    assert points == package and len(package) == 154
    assert set(tune.TABLE1_CAPS) <= set(PAPER_CAPS)
    default = job(folder, "4-*CF_default-hyperparams_train-interactions-ablation_test.json")
    assert {**default["param"], "alpha": float(default["param"]["alpha"])} == dict(tune.CF_DEFAULT)
    assert default["n_train_interactions"] == [None, *PAPER_CAPS]


def _mlp_point(param: dict) -> tuple:
    name = Path(param["train_pairs"]).name  # val_pairs_<strategy>_<n>x_profile-only_no-eval-candidates.parquet
    strategy, ratio = name.removeprefix("val_pairs_").split("_profile-only")[0].rsplit("_", 1)
    sampling = {"random": "random", "popularity_weighted": "popularity"}[strategy]
    return (tuple(json.loads(param["hidden_layer_sizes"])), param["alpha"],
            int(ratio.removesuffix("x")), sampling)


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda path: path.name)
def test_mlp_grid_is_the_job_file(folder):
    found = job(folder, "3-*SupervisedTabular_v2_unclustered-mlp_validation.json")
    assert found["split"] == "train" and found["param"]["scoring_function"] == "interaction_mlp"
    points = [_mlp_point(p) for p in expand_grid(found["param"])]
    package = [(tuple(c.values["hidden"]), c.values["alpha"], c.values["negatives_per_positive"], c.values["sampling"])
               for c in tune.grid("mlp").configs()]
    assert len(points) == len(set(points)) == 160 and set(points) == set(package)


def test_item_tag_script_defaults_are_the_papers():
    args = generate_item_tags.build_parser().parse_args(["--dataset-dir", "x", "--dataset", "goodreads_x"])
    assert (args.k, args.batch_size, args.revision, args.model) == (5, 50, None, tags.EMBEDDER)
    assert tags.default_revision(args.model) == tags.EMBEDDER_REVISION  # what the script loads
    assert tags.default_revision("org/other") is None  # another model: its latest, not the default model's commit
    assert tags.K == 5 and tags.BATCH_SIZE == 50
