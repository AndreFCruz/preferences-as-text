"""Hyperparameter tuning as the paper did it (docs/study.md; [baselines] extra for cf and mlp): `fit` scores one
config of a grid on split train (configs run in parallel), `select` picks the best by mean NDCG@10 (ties: the first
in grid order) and fits it on split test, `collect` gathers the selected test rows (`baselines.save`). Grids are the
paper's (paper/scripts/jobs: `3-*CF_grid-search_*`, `4-*CF_default-hyperparams_*`,
`3-*SupervisedTabular_v2_unclustered-mlp_*`). Files under `out`:

    <out>/<grid>/<dataset>/train/<config id>.json   one per config (+ .parquet with predictions)
    <out>/<grid>/<dataset>/selected.json            the ranking and the chosen config
    <out>/<grid>/<dataset>/test/<config id>.json    the chosen config on split test (+ .parquet)
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from textprefbench import datasets, fileio, identity, metrics
from textprefbench._version import __version__
from textprefbench.errors import InputError, IntegrityError, check_int, check_seed, say
from textprefbench.link.tables import check_locations
from textprefbench.models import als, mlp, sampling, simple, tag_features
from textprefbench.tags import profile_inputs, profiles_digest

if TYPE_CHECKING:
    from textprefbench.baselines import Scored
    from textprefbench.data import Benchmark
    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.tags import TagSet

FORMAT = 1
METHODS = ("cf", "cf_default", "mlp", "popularity", "tag_overlap")
CF_METHODS = ("cf", "cf_default")
TABLE1_CAPS = (100_000, 1_000_000)  # the training caps of CF in the paper's Table 1
CF_AXES: Mapping[str, tuple] = MappingProxyType({
    "factors": (10, 25, 50, 100, 250, 500, 1000), "regularization": (0.01, 0.1),
    "alpha": (0.4, 1.0, 4.0, 10.0, 40.0, 100.0, 400.0, 1000.0, 4000.0, 10000.0, 40000.0), "iterations": (100,)})
CF_DEFAULT: Mapping[str, object] = MappingProxyType({"factors": 100, "regularization": 0.01, "alpha": 1.0,
                                                     "iterations": 15})
MLP_AXES: Mapping[str, tuple] = MappingProxyType({
    "hidden": ((32,), (64,), (128,), (64, 32)), "alpha": (1e-4, 1e-3, 1e-2, 0.1, 1.0),
    "negatives_per_positive": (5, 10, 20, 50), "sampling": ("popularity", "random")})
CF_SETTINGS = ("factors", "regularization", "alpha", "iterations", "max_interactions", "seed")  # of als.pool_model
# method -> the settings each of its grid points sets, in the axes or fixed (popularity and tag_overlap have none)
SETTINGS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "cf": CF_SETTINGS, "cf_default": CF_SETTINGS,
    "mlp": ("hidden", "alpha", "negatives_per_positive", "sampling", "seed")})
# Options, the first four for a dataset directory built from source data, which holds the tables they read: setting
# -> (default, its values, the methods it applies to). A grid records one in its fixed values only when it is not the
# default, so that grids without them keep their config ids and digests.
OPTIONS: Mapping[str, tuple[object, tuple, tuple[str, ...]]] = MappingProxyType({
    "cap_users": ("draw", als.CAP_USERS, CF_METHODS),
    "matrix_order": ("appearance", als.MATRIX_ORDERS, CF_METHODS),
    "negatives_from": ("items", sampling.NEGATIVE_POOLS, ("mlp",)),
    "heldout_positives": (False, (False, True), ("mlp",)),
    "exclude_from_negatives": ("candidates", sampling.EXCLUSIONS, ("mlp",)),
    "shuffle_pairs": (False, (False, True), ("mlp",))})
INPUT_SETTINGS = ("max_interactions", *OPTIONS)  # fixed in a grid: one grid has one set of inputs and options
SELECTION_METRIC = "ndcg@10"  # the paper's Table 1: user-wise NDCG@10 on the validation users
REPORT_METRICS = ("auc", "ndcg@10", "mrr", "recall@10")  # the columns of Table 1
ALL_USERS = "all"  # the grid name part of an uncapped CF grid


@dataclass(frozen=True)
class Config:
    """One grid point: `values` are the method's settings, the fixed ones (seed, max_interactions) included."""

    method: str
    index: int
    values: Mapping[str, object]

    @property
    def id(self) -> str:
        """f"{method}-" + the first 12 hex digits of the SHA-256 of the canonical JSON of the values."""
        return f"{self.method}-{hashlib.sha256(identity.canonical_json(dict(self.values))).hexdigest()[:12]}"


@dataclass(frozen=True)
class Grid:
    """A method's grid: the product of `axes` (declared order, the last axis fastest), each point with `fixed`."""

    method: str
    axes: Mapping[str, tuple] = field(default_factory=dict)
    fixed: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise InputError(f"unknown method {self.method!r}: use one of {', '.join(METHODS)}")
        object.__setattr__(self, "axes", MappingProxyType({key: tuple(_value(v) for v in values)
                                                           for key, values in dict(self.axes).items()}))
        object.__setattr__(self, "fixed", MappingProxyType({key: _value(v) for key, v in dict(self.fixed).items()}))
        if chosen := [key for key in self.axes if key in INPUT_SETTINGS]:
            raise InputError(f"grid {self.method}: {chosen[0]} cannot be an axis (one grid has one set of inputs and "
                             "options): give it as a fixed value, in one grid per value")
        if (expected := SETTINGS.get(self.method)) is not None:
            optional = {name for name, (_, _, methods) in OPTIONS.items() if self.method in methods}
            if wrong := sorted(({*self.axes, *self.fixed} - optional) ^ set(expected)):
                raise InputError(f"grid {self.method}: {', '.join(wrong)} missing or not a setting of {self.method}: "
                                 f"give each of {', '.join(expected)} as an axis or fixed")

    @property
    def name(self) -> str:
        """The method, for CF its training cap, and a seed other than 0: "cf-1000000", "cf-all",
        "cf_default-100000", "mlp", "mlp-seed123", ... Grids of other seeds thus keep their own selection."""
        name = self.method
        if self.method in CF_METHODS:
            cap = self.fixed.get("max_interactions")
            name += f"-{ALL_USERS if cap is None else cap}"
        if self.fixed.get("seed", 0) != 0:
            name += f"-seed{self.fixed['seed']}"
        return name

    def configs(self) -> list[Config]:
        keys = list(self.axes)
        return [Config(self.method, index, MappingProxyType({**dict(zip(keys, point)), **self.fixed}))
                for index, point in enumerate(itertools.product(*self.axes.values()))]

    def config(self, config_id: str) -> Config:
        """The config with this id; InputError naming the grid otherwise."""
        for found in self.configs():
            if found.id == config_id:
                return found
        raise InputError(f"grid {self.name} has no config {config_id!r}: list them with `textprefbench tune grid "
                         f"--method {self.method}`")

    def sha256(self) -> str:
        """The grid's identity: its method, fixed values and axes in their order, which sets the grid indices and so
        the winner of a tie."""
        return hashlib.sha256(identity.canonical_json({"method": self.method, "axes": list(self.axes.items()),
                                                       "fixed": dict(self.fixed)})).hexdigest()


def grid(method: str, *, max_interactions: int | None = 1_000_000, seed: int = 0, **options: object) -> Grid:
    """The grid of `method`: cf (154 points), cf_default (1), mlp (160), popularity and tag_overlap (1, no
    settings). `max_interactions`: the training cap of the CF grids (None: the whole pool); ignored otherwise.
    `seed`: of the fits (the benchmark's 0). `options`: OPTIONS, each kept by the methods it applies to and
    recorded only when not its default."""
    seed = check_seed(seed)
    chosen = check_options(options, method)
    if method in CF_METHODS:
        if max_interactions is not None:
            max_interactions = check_int(max_interactions, "max_interactions", minimum=1)
        if chosen.get("cap_users") == "table":
            als.cap_table(max_interactions)  # a train_caps table per cap: refused without one
        fixed = {"max_interactions": max_interactions, "seed": seed, **chosen}
        if method == "cf":
            return Grid(method, CF_AXES, fixed)
        return Grid(method, {}, {**CF_DEFAULT, **fixed})
    if method == "mlp":
        return Grid(method, MLP_AXES, {"seed": seed, **chosen})
    return Grid(method)


def grids(methods: Sequence[str] = METHODS, *, caps: Sequence[int | None] = TABLE1_CAPS, seed: int = 0,
          **options: object) -> list[Grid]:
    """The grids of `methods`, CF ones once per training cap of `caps`, with the OPTIONS `options`."""
    return [grid(method, max_interactions=cap, seed=seed, **options) for method in dict.fromkeys(methods)
            for cap in (caps if method in CF_METHODS else [None])]


def check_options(options: Mapping[str, object], method: str | None = None) -> dict:
    """The OPTIONS of `options` that are not their default and apply to `method` (all methods if None); InputError
    for an unknown option or value."""
    chosen = {}
    for name, value in options.items():
        if name not in OPTIONS:
            raise InputError(f"unknown option {name!r}: use {', '.join(OPTIONS)}")
        default, values, methods = OPTIONS[name]
        if value not in values:
            raise InputError(f"{name} must be one of {', '.join(map(str, values))}, not {value!r}")
        if value != default and (method is None or method in methods):
            chosen[name] = value
    return chosen


# --- scoring ---------------------------------------------------------------------------------------------------


def score(bench: Benchmark, config: Config, dataset: str, split: str, *, profiles: ProfileSet | None = None,
          tags: TagSet | None = None, threads: int = 0, allow_missing: bool = False
          ) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """(the split's candidates in file order, float64 scores aligned with them, fit settings) of one config. cf and
    cf_default take the clicks_1m path (`als.pool_model`, `als.fold_in_scores`); own `profiles` need own `tags` for
    mlp and tag_overlap."""
    datasets.check_split(split)
    values: dict[str, Any] = dict(config.values)
    if config.method == "mlp":  # it reads the candidates itself
        candidates, scores, settings = mlp.benchmark_mlp(
            bench, dataset, split, alpha=values["alpha"], negatives_per_positive=values["negatives_per_positive"],
            hidden=tuple(values["hidden"]), seed=values["seed"], sampling=values["sampling"], profiles=profiles,
            tags=tags, allow_missing=allow_missing, **{name: values[name] for name in OPTIONS if name in values})
        return candidates, scores, {key: settings[key] for key in ("n_pairs", "n_positive", "n_tags", "epochs")}
    candidates = bench.candidates(dataset, split)
    if config.method in CF_METHODS:
        scores, n_interactions = als.benchmark_scores(bench, dataset, split, candidates,
                                                      threads=check_int(threads, "threads"), **values)
        return candidates, scores, {"n_interactions": n_interactions}
    if config.method == "popularity":
        return candidates, simple.benchmark_popularity(bench, dataset, candidates), {}
    return candidates, tag_features.benchmark_tag_overlap(bench, dataset, split, candidates, profiles=profiles,
                                                          tags=tags, allow_missing=allow_missing), {}


def inputs(bench: Benchmark, config: Config, dataset: str, split: str, *, profiles: ProfileSet | None = None,
           tags: TagSet | None = None) -> dict:
    """The digests of the tables a config reads on `split`, keyed "<table>/<split>" ("pool", "items" and
    "item_tags/<vocabulary>" otherwise); own profiles as "own:<digest>", own item tags as "own:<digest>". With own
    profiles, "published_profiles/<split>" and "user_order/<split>" define the users they must cover."""
    method = config.method
    found = {f"candidates/{split}": bench.input_digest(dataset, "candidates", split)}
    if method in CF_METHODS:
        found[f"history/{split}"] = bench.input_digest(dataset, "history", split)
        found["pool"] = bench.input_digest(dataset, "interactions", "pool")
    elif method == "popularity":
        found["items"] = bench.input_digest(dataset, "items", "items")
    elif method in ("mlp", "tag_overlap"):
        sources = _profile_splits(method, split)
        if method == "mlp":
            found["items"] = bench.input_digest(dataset, "items", "items")
            found["candidates/train"] = bench.input_digest(dataset, "candidates", "train")
        for source in sources:
            found[f"profiles/{source}"] = profiles_digest(bench, dataset, source, profiles)
            if profiles is not None:  # the published profiles and user_order define the users own ones must cover
                found[f"published_profiles/{source}"] = bench.input_digest(dataset, "profiles", source)
            if method == "mlp":
                found[f"history/{source}"] = bench.input_digest(dataset, "history", source)
            if method == "mlp" or profiles is not None:
                found[f"user_order/{source}"] = bench.input_digest(dataset, "user_order", source)
        found[f"item_tags/{split}"] = ("own:" + tags.digest(dataset, split) if tags is not None
                                       else bench.input_digest(dataset, "item_tags", "items"))
    return dict(sorted({**found, **option_inputs(bench, config, dataset, split)}.items()))


def option_inputs(bench: Benchmark, config: Config, dataset: str, split: str) -> dict:
    """The digests of the tables the OPTIONS of `config` read (train_caps/<cap>, catalogue, heldout/<split>);
    InputError naming the option when the dataset has no such table."""
    values, tables = config.values, []
    if values.get("cap_users") == "table":
        tables.append(("--cap-users table", "train_caps", als.cap_table(values["max_interactions"])))
    if values.get("negatives_from") == "catalogue":
        tables.append(("--negatives-from catalogue", "catalogue", "items"))
    if values.get("heldout_positives"):
        tables += [("--heldout-positives", "heldout", source) for source in _profile_splits(config.method, split)]
    found = {}
    for option, table, part in tables:
        if datasets.table_path(dataset, table, part) not in bench.manifest["files"]:
            raise InputError(f"{option} reads the table {table}/{part}, which {bench.root} has not for {dataset}: "
                             "pass a dataset directory built from source data that holds it, or leave the option out")
        found[f"{table}/{part}" if part != "items" else table] = bench.input_digest(dataset, table, part)
    return found


def _profile_splits(method: str, split: str) -> list[str]:
    """The splits whose profiles a config of `method` reads when it scores `split`."""
    return datasets.training_splits(split) if method == "mlp" else [split]


def _sources(bench: Benchmark, config: Config, dataset: str, split: str, profiles: ProfileSet | None,
             tags: TagSet | None, allow_missing: bool) -> tuple[dict | None, dict | None]:
    """(profiles: {split: {digest, writer_model, missing}}, tags: {digest, embedder, embedder_commit, k,
    batch_size}) of the profiles and item tags a config reads, for people reading a result; None if it reads
    none."""
    if config.method not in ("mlp", "tag_overlap"):
        return None, None
    sources = _profile_splits(config.method, split)
    found_profiles = {}
    for source in sources:
        found = profile_inputs(bench, dataset, source, profiles, allow_missing)
        found_profiles[source] = {"digest": found["profiles"], "writer_model": found["writer_model"],
                                  "missing": found["missing_profiles"]}
    if tags is None:
        found_tags = {"digest": bench.input_digest(dataset, "item_tags", "items"), "published": True}
    else:
        provenance = tags.provenance(dataset, split)
        found_tags = {"digest": "own:" + tags.digest(dataset, split), "folder": str(tags.root.resolve()),
                      **{key: provenance.get(key) for key in ("embedder", "embedder_commit", "k", "batch_size")}}
    return found_profiles, found_tags


# --- fit, select, collect --------------------------------------------------------------------------------------


def result_path(out: Path, grid: Grid, dataset: str, split: str, config: Config) -> Path:
    return Path(out) / grid.name / dataset / split / f"{config.id}.json"


def fit(bench: Benchmark, grid: Grid, config: Config, dataset: str, out: Path, *, profiles: ProfileSet | None = None,
        tags: TagSet | None = None, threads: int = 0, ties: metrics.TieMode = "average",
        save_predictions: bool = False, allow_missing: bool = False) -> Path:
    """Score one config on split train and write its result (and predictions with `save_predictions`); returns the
    JSON path. A result already there is kept (a rerun resumes); one of another grid, other inputs or another tie
    mode is an InputError ("use another --out")."""
    return _fit_split(bench, grid, config, dataset, "train", out, profiles=profiles, tags=tags, threads=threads,
                      ties=ties, save_predictions=save_predictions, allow_missing=allow_missing)


def select(bench: Benchmark, grid: Grid, dataset: str, out: Path, *, profiles: ProfileSet | None = None,
           tags: TagSet | None = None, metric: str = SELECTION_METRIC, partial: bool = False, threads: int = 0,
           allow_missing: bool = False) -> dict:
    """Pick the config with the highest unrounded mean `metric` on split train (ties: the lowest grid index), fit it
    on split test with the train results' tie mode, and write the test result, its predictions and `selected.json`
    (the last selection; returned). Every config needs its train result unless `partial`; results of another grid,
    tie mode or inputs, and a selection of another grid (such as other OPTIONS), are an InputError; a test result
    already there is kept."""
    if metric not in REPORT_METRICS:
        raise InputError(f"unknown selection metric {metric!r}: use one of {', '.join(REPORT_METRICS)}")
    configs = grid.configs()
    current = inputs(bench, configs[0], dataset, "train", profiles=profiles, tags=tags)
    found = _train_results(out, grid, dataset, current)
    missing = [config.id for config in configs if config.id not in found]
    cap = (f", or choose the training caps to select with --max-interactions (this grid's: "
           f"{grid.fixed.get('max_interactions') or 'none'})" if grid.method in CF_METHODS else "")
    if missing and not partial:
        raise InputError(f"{len(missing)} of {len(configs)} configs of {grid.name} on {dataset} have no train result "
                         f"(first {missing[0]}): run `textprefbench tune fit` for them, or pass --partial{cap}")
    if not found:
        raise InputError(f"no config of {grid.name} on {dataset} has a train result under {out}: run `textprefbench "
                         f"tune fit` first{cap}")
    file = Path(out) / grid.name / dataset / "selected.json"
    earlier = _read(file, "tune-select") if file.is_file() else None
    if earlier is not None and earlier["grid_sha256"] != grid.sha256():
        raise InputError(f"{file} is a selection with other options: use another --out, or delete it to replace it")
    modes = {saved["ties"] for saved in found.values()}
    if len(modes) > 1:
        raise InputError(f"the train results of {grid.name} on {dataset} use different tie modes "
                         f"({', '.join(sorted(modes))}): fit them again with one --ties")
    ties = modes.pop()
    ranking = sorted(({"config_id": config.id, "grid_index": config.index, "value": found[config.id]["means"][metric]}
                      for config in configs if config.id in found), key=lambda row: (-row["value"], row["grid_index"]))
    best = grid.config(ranking[0]["config_id"])
    test = _fit_split(bench, grid, best, dataset, "test", out, profiles=profiles, tags=tags, threads=threads,
                      ties=ties, save_predictions=True, allow_missing=allow_missing)
    selected = {"format": FORMAT, "kind": "tune-select", "version": __version__, "grid": grid.name,
                "grid_sha256": grid.sha256(), "method": grid.method, "dataset": dataset, "metric": metric,
                "ties": ties, "n_configs": len(configs), "missing": missing,
                "inputs_sha256": identity.inputs_sha256(current),
                "ranking": ranking,
                "selected": {"config_id": best.id, "grid_index": best.index, "config": dict(best.values),
                             "train": found[best.id]["summary"]},
                "test": test.relative_to(Path(out) / grid.name / dataset).as_posix()}
    fileio.write_json_atomic(file, selected)
    if earlier is not None and any(earlier[key] != selected[key] for key in ("metric", "missing")):
        say(f"{dataset} {grid.name}: this selection replaces the earlier one (by {earlier['metric']}, "
            f"{len(earlier['missing'])} configs missing)")
    return selected


def _train_results(out: Path, grid: Grid, dataset: str, current: dict) -> dict[str, dict]:
    """config id -> its train result under `out`. InputError for one of another grid or of other inputs than
    `current`, or if there are only results of another seed or other OPTIONS, whose configs have other ids."""
    found = {}
    for config in grid.configs():
        path = result_path(out, grid, dataset, "train", config)
        if not path.is_file():
            continue
        saved = found[config.id] = _read(path, "tune-result")
        if saved["grid_sha256"] != grid.sha256():
            raise InputError(f"{path} is a result of another grid: use another --out")
        if differ := identity.differing(saved["inputs"], current):
            raise InputError(f"{path} was fitted on other inputs ({', '.join(differ)} differ): pass the inputs it "
                             "was fitted on, or fit it again into another --out")
    others = [] if found else sorted((Path(out) / grid.name / dataset / "train").glob("*.json"))
    if others and (differ := identity.differing(_read(others[0], "tune-result")["config"], grid.fixed,
                                                ("seed", *OPTIONS))):
        flags = ", ".join("--" + name.replace("_", "-") for name in differ)
        raise InputError(f"the train results of {grid.name} on {dataset} under {out} were fitted with other options "
                         f"({flags} differ): pass the options of their `tune grid`")
    return found


def selection(selected: Mapping[str, Any]) -> dict:
    """How a selected.json chose its config: the selection metric, the grid's number of configs, the ids of those
    without a train result (a `partial` selection), whether it was partial, and the digest of the train inputs."""
    missing = list(selected["missing"])
    return {"metric": selected["metric"], "n_configs": selected["n_configs"], "missing": missing,
            "partial": bool(missing), "inputs_sha256": selected["inputs_sha256"]}


def describe_selection(found: Mapping[str, Any]) -> str:
    """"" for a full selection by SELECTION_METRIC; otherwise its metric and how many configs it ranked, such as
    "by auc" or "partial 3/160"."""
    parts = []
    if found.get("metric") != SELECTION_METRIC:
        parts.append(f"by {found.get('metric')}")
    if found.get("missing"):
        parts.append(f"partial {found['n_configs'] - len(found['missing'])}/{found['n_configs']}")
    return ", ".join(parts)


def collect(bench: Benchmark, out: Path, *, runs: Mapping[str, Path] | None = None) -> list[Scored]:
    """The study rows (`rows="study"`, REPORT_METRICS) of every `<out>/<grid>/<dataset>/selected.json` (method key =
    grid name), each checked against its predictions and the current candidates (IntegrityError), plus the runs of
    `runs` (text_<name> -> folder, `baselines.score`) with the selections' one tie mode. Settings: grid, config,
    inputs, profiles, tags, ties, the train summary and `selection` (`describe_selection`)."""
    from textprefbench import baselines

    rows = [_study_row(bench, path) for path in sorted(Path(out).glob("*/*/selected.json"))]
    modes = sorted({row.settings["ties"] for row in rows})
    if len(modes) > 1:
        raise InputError(f"the selections under {out} use different tie modes ({', '.join(modes)}): fit and select "
                         "them again with one --ties")
    ties = modes[0] if modes else "average"
    options = baselines.Options(runs=dict(runs or {}))
    for key, folder in options.runs.items():
        held = [dataset for dataset in bench.datasets if (folder / dataset / "test").is_dir()]
        if not held:
            raise InputError(f"--runs {key}={folder} holds no <dataset>/test folder of a dataset of {bench.root}: "
                             "pass the --out folder of a `textprefbench run` on the test split")
        for dataset in held:
            found = baselines.score(bench, key, dataset, "test", options=options)
            summary = metrics.summarise(found.candidates, found.scores, metrics=REPORT_METRICS, ties=ties)
            rows.append(dataclasses.replace(found, settings={**found.settings, "ties": ties}, result=summary,
                                            rows="study"))
    return rows


def _study_row(bench: Benchmark, path: Path) -> Scored:
    """The selected test row of the selection `path`, checked against its predictions and the current candidates."""
    from textprefbench import baselines

    selected = _read(path, "tune-select")
    result_file = path.parent / selected["test"]
    result, dataset = _read(result_file, "tune-result"), selected["dataset"]
    if dataset not in bench.datasets:
        raise InputError(f"{path} is of dataset {dataset}, which {bench.root} does not hold")
    candidates = bench.candidates(dataset, "test")
    if result["inputs"]["candidates/test"] != bench.input_digest(dataset, "candidates", "test"):
        raise IntegrityError(f"{result_file} was scored on other test candidates than {bench.root}'s")
    predictions = metrics.read_predictions(result_file.with_suffix(".parquet"))
    summary = metrics.summarise(candidates, predictions, metrics=REPORT_METRICS, ties=result["ties"])
    if summary != result["summary"]:
        raise IntegrityError(f"the predictions next to {result_file} give another summary: delete it and run "
                             "`textprefbench tune select` again")
    scores = candidates[["user_id", "item_id"]].merge(predictions, on=["user_id", "item_id"], how="left")
    settings = {"grid": selected["grid"], "config_id": result["config_id"], "config": result["config"],
                "inputs": result["inputs"], "profiles": result["profiles"], "tags": result["tags"],
                "ties": result["ties"], "train": selected["selected"]["train"], "selection": selection(selected)}
    return baselines.Scored(selected["grid"], dataset, "test", candidates, scores.score.to_numpy(dtype=np.float64),
                            settings, summary, "study")


def _fit_split(bench: Benchmark, grid: Grid, config: Config, dataset: str, split: str, out: Path, *,
               profiles: ProfileSet | None, tags: TagSet | None, threads: int, ties: metrics.TieMode,
               save_predictions: bool, allow_missing: bool) -> Path:
    metrics.check_ties(ties)
    config = grid.config(config.id)  # the grid's own point: its index and values are recorded
    path = result_path(out, grid, dataset, split, config)
    predictions_file = path.with_suffix(".parquet")
    used = inputs(bench, config, dataset, split, profiles=profiles, tags=tags)
    wanted = {"grid_sha256": grid.sha256(), "inputs_sha256": identity.inputs_sha256(used), "ties": ties}
    if path.is_file():
        if differ := identity.differing(_read(path, "tune-result"), wanted, wanted):
            raise InputError(f"{path} holds a result of other inputs or settings ({', '.join(differ)} differ): use "
                             "another --out")
        if not save_predictions or predictions_file.is_file():
            return path
    check_locations(bench, out, flag="out", private=save_predictions, files=[path])  # predictions name users
    started = time.monotonic()
    candidates, scores, settings = score(bench, config, dataset, split, profiles=profiles, tags=tags,
                                         threads=threads, allow_missing=allow_missing)
    table = metrics.per_user(candidates, scores, metrics=REPORT_METRICS, ties=ties)
    summary = metrics.summarise(candidates, scores, metrics=REPORT_METRICS, ties=ties)
    predictions = None
    if save_predictions:
        frame = candidates[["user_id", "item_id"]].assign(score=np.asarray(scores, dtype=np.float64))
        fileio.write_table_private(datasets.to_arrow(frame, where=str(predictions_file)), predictions_file)
        predictions = {"file": predictions_file.name, "sha256": fileio.sha256_file(predictions_file)}
    found_profiles, found_tags = _sources(bench, config, dataset, split, profiles, tags, allow_missing)
    fileio.write_json_atomic(path, {
        "format": FORMAT, "kind": "tune-result", "version": __version__, "grid": grid.name,
        "grid_sha256": wanted["grid_sha256"], "method": config.method, "dataset": dataset, "split": split,
        "config_id": config.id, "grid_index": config.index, "config": dict(config.values), "inputs": used,
        "inputs_sha256": wanted["inputs_sha256"], "profiles": found_profiles, "tags": found_tags, "ties": ties,
        "means": {name: float(table[name].to_numpy().mean()) for name in REPORT_METRICS},  # unrounded: selection
        "summary": summary, "settings": settings, "predictions": predictions, "platform": _platform(),
        "threads": threads, "seconds": round(time.monotonic() - started, 3)})
    return path


def _read(path: Path, kind: str) -> dict:
    found = fileio.read_json(path)
    if not isinstance(found, dict) or found.get("kind") != kind or found.get("format") != FORMAT:
        raise InputError(f"{path} is not a {kind} file of this textprefbench: use another --out")
    return found


def _value(value: object) -> object:
    """A grid value as JSON-native: tuples as lists, numpy scalars as Python ones."""
    if isinstance(value, (tuple, list)):
        return [_value(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def _platform() -> dict:
    """The software and CPU a fit ran on (fits are exact on one platform only)."""
    found = {"python": platform.python_version(),
             **fileio.package_versions(("numpy", "pandas", "scipy", "scikit-learn", "implicit"))}
    try:
        import threadpoolctl

        blas = [f"{info.get('internal_api')} {info.get('version')} {info.get('architecture')}"
                for info in threadpoolctl.threadpool_info() if info.get("user_api") == "blas"]
        found["blas"] = "; ".join(blas) or None
    except ImportError:
        found["blas"] = None
    found["cpu"] = _cpu()
    return found


def _cpu() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()
