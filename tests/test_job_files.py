"""Consistency checks of the job files under ``scripts/jobs/``."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

JOBS_DIR = Path(__file__).parent.parent / "scripts" / "jobs"
DATASET_DIRS = sorted(p for p in JOBS_DIR.iterdir() if p.is_dir())


def _entries(job_file: Path) -> list[dict]:
    raw = json.loads(job_file.read_text())
    return raw if isinstance(raw, list) else [raw]


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _strings(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _strings(item)


def test_six_dataset_directories():
    assert len(DATASET_DIRS) == 6


@pytest.mark.parametrize("dataset_dir", DATASET_DIRS, ids=lambda p: p.name)
def test_one_eval_points_file_per_split(dataset_dir: Path):
    """All models of a dataset are evaluated on the same eval-point file of each split."""
    files = {"test": set(), "validation": set()}
    for job_file in sorted(dataset_dir.glob("*.json")):
        for entry in _entries(job_file):
            path = entry.get("eval_points_path")
            if path is not None:
                files[entry["eval_split"]].add(path)
    for split, paths in files.items():
        assert len(paths) <= 1, f"{dataset_dir.name} {split}: {sorted(paths)}"
        for path in paths:
            assert re.search(rf"/eval_points/eval-points_[a-z0-9_]+_{split}_seed-\d+_n-users-\d+_split-[0-9a-f]{{8}}_"
                             r"[0-9a-f]{8}\.pkl$", path), path


SPLIT_KEYS = ("n_test_users", "n_validation_users", "test_frac", "validation_frac", "seed")


@pytest.mark.parametrize("dataset_dir", DATASET_DIRS, ids=lambda p: p.name)
def test_one_set_of_split_arguments_per_dataset(dataset_dir: Path):
    """Every job of a dataset that builds the split passes the same split arguments (1% fractions, seed 123)."""
    seen = set()
    for job_file in sorted(dataset_dir.glob("*.json")):
        for entry in _entries(job_file):
            if "test_frac" in entry:
                seen.add(tuple(entry.get(key) for key in SPLIT_KEYS))
    assert len(seen) == 1, f"{dataset_dir.name}: {sorted(seen, key=str)}"
    (n_test, n_validation, test_frac, validation_frac, seed), = seen
    assert (test_frac, validation_frac, seed) == (0.01, 0.01, 123)
    assert (n_test, n_validation) in ((1000, 1000), (None, None))


@pytest.mark.parametrize("dataset_dir", DATASET_DIRS, ids=lambda p: p.name)
def test_one_split_hash_per_dataset(dataset_dir: Path):
    """Profile, tag and eval-point files named by a dataset's job files all belong to one split."""
    hashes = set()
    for job_file in sorted(dataset_dir.glob("*.json")):
        for value in _strings(_entries(job_file)):
            hashes.update(re.findall(r"split-([0-9a-f]{8})_", value))
            hashes.update(re.findall(r"_(?:test|validation)_([0-9a-f]{8})(?:\.json|/|$)", value))
    assert len(hashes) == 1, f"{dataset_dir.name}: {sorted(hashes)}"


@pytest.mark.parametrize("dataset_dir", DATASET_DIRS, ids=lambda p: p.name)
def test_merged_tag_directory_is_the_one_the_tag_script_writes(dataset_dir: Path):
    """``cluster_user_tags_validation_fit.py`` writes ``..._merged_val_test_<hash>/`` when both profile files
    belong to one split; the job files must name that directory."""
    merged = set()
    for job_file in sorted(dataset_dir.glob("*.json")):
        for value in _strings(_entries(job_file)):
            merged.update(re.findall(r"_merged_val_[a-z0-9_]+(?=/)", value))
    assert merged and all(re.fullmatch(r"_merged_val_test_[0-9a-f]{8}", name) for name in merged), sorted(merged)


@pytest.mark.parametrize("dataset_dir", DATASET_DIRS, ids=lambda p: p.name)
def test_training_negatives_exclude_the_eval_candidates(dataset_dir: Path):
    """The pair jobs pass the eval points of the split the pairs are for, and the MLP jobs train on those pairs."""
    eval_points = {"validation": set(), "test": set()}
    for job_file in sorted(dataset_dir.glob("[34]-*.json")):
        for entry in _entries(job_file):
            if "eval_points_path" in entry:
                eval_points[entry["eval_split"]].add(entry["eval_points_path"])
    pair_entries = _entries(dataset_dir / "1.5-generate-tabular-train-pairs.json")
    assert sorted(entry["user_source"] for entry in pair_entries) == ["validation", "validation_test"]
    for entry in pair_entries:
        split = "validation" if entry["user_source"] == "validation" else "test"
        excluded = entry["exclude_eval_candidates_path"]
        assert re.search(rf"/eval_points/eval-points_[a-z0-9_]+_{split}_seed-\d+_n-users-\d+_split-[0-9a-f]{{8}}_"
                         r"[0-9a-f]{8}\.pkl$", excluded), excluded
        if eval_points[split]:      # datasets whose evaluation jobs name the eval-point file
            assert {excluded} == eval_points[split]
    n_mlp_jobs = 0
    for job_file in sorted(dataset_dir.glob("*unclustered-mlp*.json")):
        split = "validation" if job_file.name.startswith("3-") else "test"
        for entry in _entries(job_file):
            grids = entry["eval_params"] if isinstance(entry["eval_params"], list) else [entry["eval_params"]]
            for params in grids:
                name = params["model_train_eval_points_path"].rsplit("/", 1)[-1]
                prefix = "val_pairs_" if split == "validation" else "val_test_pairs_"
                assert name.startswith(prefix) and name.endswith("_no-eval-candidates.pkl"), name
                n_mlp_jobs += 1
    assert n_mlp_jobs > 0
