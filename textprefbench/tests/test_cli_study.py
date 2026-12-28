"""`tags` and `tune` on a fake download: tag sets, the printed fit commands run as given, select, collect, refusals."""
import json
import shlex
import shutil
import stat

import fakes
import pytest
from cli_fakes import fit_and_select, make_download, stub_run, textprefbench

from textprefbench import baselines, datasets, tags, tune
from textprefbench.data import Benchmark

SMALL = {"cf": tune.Grid("cf", {"factors": (4, 6), "regularization": (0.01,), "alpha": (1.0,), "iterations": (3,)},
                         {"max_interactions": 120, "seed": 0}),
         "mlp": tune.Grid("mlp", {"hidden": ((8,),), "alpha": (1e-3,), "negatives_per_positive": (2,),
                                  "sampling": ("popularity", "random")}, {"seed": 0})}


@pytest.fixture
def root(tmp_path):
    """A download per test (conftest's is shared by the module): these tests write into it."""
    return make_download(tmp_path / "bench")


@pytest.fixture
def fake_embedder(monkeypatch):
    models = []

    def load(name, *, revision=None, device=None):
        models.append((name, revision, device))
        return fakes.FakeEmbedder()

    monkeypatch.setattr(tags, "load_embedder", load)
    return models


@pytest.fixture
def small_grids(monkeypatch):
    grid = tune.grid

    def small(method, *, max_interactions=1_000_000, seed=0, **options):
        chosen = tune.check_options(options, method)
        if method == "cf":
            return tune.Grid("cf", SMALL["cf"].axes, {"max_interactions": max_interactions, "seed": seed, **chosen})
        if method == "mlp":
            return tune.Grid("mlp", SMALL["mlp"].axes, {"seed": seed, **chosen})
        return grid(method, max_interactions=max_interactions, seed=seed, **options)

    monkeypatch.setattr(tune, "grid", small)


def test_tags_writes_the_tag_sets(root, tmp_path, capsys, fake_embedder):
    linked = fakes.linked_dir(root)
    profiles = fakes.write_own_profiles(Benchmark(root), tmp_path / "profiles")
    argv = ["tags", "--data", root, "--linked", linked, "--profiles", profiles, "--out", tmp_path / "tags"]
    code, out, err = textprefbench(capsys, *argv, "--batch-size", "16")
    assert code == 0, err
    assert fake_embedder == [(tags.EMBEDDER, tags.EMBEDDER_REVISION, None)]
    assert out.count("item tags in") == 4
    found = tags.TagSet(tmp_path / "tags")
    assert found.provenance("amazon_x", "test")["batch_size"] == 16
    code, _, err = textprefbench(capsys, *argv, "--k", "3")
    assert code == 2 and "use another --out" in err
    assert len(fake_embedder) == 1  # the identity of the files there is checked before the load
    code, out, err = textprefbench(capsys, *argv, "--batch-size", "16")
    assert code == 0 and out.count("item tags in") == 4 and len(fake_embedder) == 1  # all kept: no load
    # A derive stopped between the Parquet and its .json is made again in the same folder.
    tags.tags_path(tmp_path / "tags", "amazon_x", "train").with_suffix(".json").unlink()
    code, out, err = textprefbench(capsys, *argv, "--batch-size", "16")
    assert code == 0 and "matching the tags of train" in err and len(fake_embedder) == 2
    assert found.provenance("amazon_x", "train")["batch_size"] == 16
    fewer = fakes.write_own_profiles(Benchmark(root), tmp_path / "fewer", drop=1)
    code, _, err = textprefbench(capsys, "tags", "--data", root, "--linked", linked, "--profiles", fewer, "--out",
                                 tmp_path / "tags2")
    assert code == 2 and "own profiles cover 11 of 12 users" in err and len(fake_embedder) == 2  # before the load


@pytest.mark.needs_file_modes
def test_finished_tags_in_a_read_only_folder_are_kept(root, tmp_path, capsys, fake_embedder):
    out = tmp_path / "tags"
    argv = ["tags", "--data", root, "--linked", fakes.linked_dir(root), "--out", out]
    assert textprefbench(capsys, *argv, "--dataset", "goodreads_x")[0] == 0
    (out / "goodreads_x").chmod(0o555)
    try:
        code, out_text, err = textprefbench(capsys, *argv)
    finally:
        (out / "goodreads_x").chmod(0o700)
    assert code == 0 and out_text.count("item tags in") == 4, err
    assert "goodreads_x (test): item tags already in" in err


def test_another_embedder_gets_its_own_revision(root, tmp_path, capsys, fake_embedder):
    """The default revision is the default embedder's only; another Hub model gets its latest, or the revision given."""
    linked = fakes.linked_dir(root)
    profiles = fakes.write_own_profiles(Benchmark(root), tmp_path / "profiles")
    argv = ["tags", "--data", root, "--linked", linked, "--profiles", profiles, "--dataset", "amazon_x", "--split",
            "test", "--embedder", "org/other"]
    code, _, err = textprefbench(capsys, *argv, "--out", tmp_path / "a")
    assert code == 0, err
    assert fake_embedder == [("org/other", None, None)]
    assert tags.TagSet(tmp_path / "a").provenance("amazon_x", "test")["embedder_revision"] is None
    code, _, err = textprefbench(capsys, *argv, "--embedder-revision", "abc123", "--out", tmp_path / "b")
    assert code == 0 and fake_embedder[-1] == ("org/other", "abc123", None), err
    code, _, err = textprefbench(capsys, *argv, "--embedder", tags.EMBEDDER, "--embedder-revision", "none", "--out",
                                 tmp_path / "c")
    assert code == 0 and fake_embedder[-1] == (tags.EMBEDDER, "main", None), err  # the latest


def test_tune_flow(root, tmp_path, capsys, fake_embedder, small_grids, baselines_extra):
    linked = fakes.linked_dir(root)
    profiles = fakes.write_own_profiles(Benchmark(root), tmp_path / "profiles")
    assert textprefbench(capsys, "tags", "--data", root, "--linked", linked, "--profiles", profiles, "--out",
                         tmp_path / "tags")[0] == 0
    inputs = ["--data", root, "--linked", linked, "--profiles", profiles, "--tags", tmp_path / "tags", "--out",
              tmp_path / "study"]
    grids = ["--method", "cf", "--method", "cf_default", "--method", "mlp", "--method", "popularity",
             "--method", "tag_overlap", "--max-interactions", "120"]
    code, out, err = textprefbench(capsys, "tune", "grid", *inputs, *grids)
    assert code == 0, err
    lines = out.splitlines()
    assert len(lines) == 2 * (2 + 1 + 2 + 1 + 1)  # per dataset: cf 2, cf_default 1, mlp 2, popularity, tag_overlap
    assert "cf-120: 4 commands" in err and "mlp: 4 commands" in err
    code, configs, _ = textprefbench(capsys, "tune", "grid", *inputs, *grids, "--json")
    rows = [json.loads(line) for line in configs.splitlines()]
    assert [row["argv"] for row in rows] == [shlex.split(line) for line in lines]
    assert all(set(row) == {"dataset", "grid", "argv", "config_id", "grid_index", "config"} for row in rows)
    code, parts, _ = textprefbench(capsys, "tune", "grid", *inputs, *grids, "--parts", "2", "--json")
    rows = [json.loads(line) for line in parts.splitlines()]
    assert all(set(row) == {"dataset", "grid", "part", "argv"} for row in rows)  # as docs/study.md: no config
    assert {row["part"] for row in rows if row["grid"] == "cf-120"} == {"0/2", "1/2"}
    assert {row["part"] for row in rows if row["grid"] == "popularity"} == {"0/1"}  # never more parts than configs
    for line in lines:  # each line runs as printed (a cluster job each)
        argv = shlex.split(line)
        assert argv[:3] == ["textprefbench", "tune", "fit"] and str(tmp_path / "study") in argv
        code, _, err = textprefbench(capsys, *argv[1:])
        assert code == 0, err
    code, out, err = textprefbench(capsys, "tune", "select", *inputs, *grids)
    assert code == 0, err
    assert out.count("ndcg@10 train") == 10
    code, out, err = textprefbench(capsys, "tune", "collect", "--data", root, "--out", tmp_path / "study", "--save",
                                   tmp_path / "study.json")
    assert code == 0, err
    assert "Recall@10 (test; train in brackets)" in out and "| mlp |" in out
    saved = json.loads((tmp_path / "study.json").read_text())
    assert set(saved) == {"cf-120", "cf_default-120", "mlp", "popularity", "tag_overlap"}
    assert saved["mlp"]["settings"]["amazon_x"]["profiles"]["train"]["writer_model"] == "fake/own-writer"
    # A part runs the configs with index % n == i.
    code, out, _ = textprefbench(capsys, "tune", "fit", *inputs, "--method", "cf", "--max-interactions", "120",
                                 "--part", "1/2", "--dataset", "amazon_x")
    assert code == 0 and len(out.splitlines()) == 1 and SMALL["cf"].configs()[1].id in out


def test_selections_of_two_seeds_are_both_kept(root, tmp_path, capsys, small_grids, baselines_extra):
    """Grids of another seed have another name: `tune select` of seed 1 does not replace the selection of seed 0."""
    common = ["--data", root, "--linked", fakes.linked_dir(root), "--out", tmp_path / "study", "--dataset",
              "amazon_x", "--method", "cf", "--max-interactions", "120"]
    for seed in ("0", "1"):
        assert textprefbench(capsys, "tune", "fit", *common, "--seed", seed, "--all")[0] == 0
        code, _, err = textprefbench(capsys, "tune", "select", *common, "--seed", seed)
        assert code == 0 and "replaces" not in err, err
    for name, seed in (("cf-120", 0), ("cf-120-seed1", 1)):
        selected = json.loads((tmp_path / "study" / name / "amazon_x" / "selected.json").read_text())
        assert selected["grid"] == name and selected["selected"]["config"]["seed"] == seed
    code, out, err = textprefbench(capsys, "tune", "collect", "--data", root, "--out", tmp_path / "study")
    assert code == 0 and "| cf-120 |" in out and "| cf-120-seed1 |" in out, err


def test_collect_marks_selections_by_another_metric_or_partial(root, tmp_path, capsys, small_grids,
                                                               baselines_extra):
    linked = fakes.linked_dir(root)
    inputs = ["--data", root, "--linked", linked, "--out", tmp_path / "study", "--dataset", "amazon_x"]
    cf = ["--method", "cf", "--max-interactions", "120"]
    first = SMALL["cf"].configs()[0].id
    assert textprefbench(capsys, "tune", "fit", *inputs, *cf, "--config", first)[0] == 0
    code, _, err = textprefbench(capsys, "tune", "select", *inputs, *cf, "--partial", "--metric", "auc")
    assert code == 0 and "replaces" not in err  # nothing selected before
    code, out, err = textprefbench(capsys, "tune", "collect", "--data", root, "--out", tmp_path / "study", "--save",
                                   tmp_path / "study.json")
    assert code == 0, err
    assert out.count("[by auc, partial 1/2]") == 4 and "tune select --partial" in out
    selection = json.loads((tmp_path / "study.json").read_text())["cf-120"]["settings"]["amazon_x"]["selection"]
    assert selection["metric"] == "auc" and selection["partial"] and selection["n_configs"] == 2
    assert textprefbench(capsys, "tune", "fit", *inputs, *cf, "--all")[0] == 0
    code, _, err = textprefbench(capsys, "tune", "select", *inputs, *cf)
    assert code == 0 and "this selection replaces the earlier one (by auc, 1 configs missing)" in err
    code, out, _ = textprefbench(capsys, "tune", "collect", "--data", root, "--out", tmp_path / "study")
    assert code == 0 and "[by" not in out and "partial" not in out  # a full selection by ndcg@10 has no note
    code, _, err = textprefbench(capsys, "tune", "select", *inputs, *cf)
    assert code == 0 and "replaces" not in err  # the same selection again


TAGS = ["tags", "--data", "{root}", "--linked", "{linked}", "--profiles", "{profiles}", "--dataset", "amazon_x",
        "--out"]
TUNE = ["--data", "{root}", "--method", "popularity", "--dataset", "amazon_x", "--out", "{out}"]
BASELINES = ["baselines", "popularity", "--data", "{root}", "--linked", "{linked}", "--dataset", "amazon_x"]
IN_LINKED = "is inside the link output {linked}: write it elsewhere"
GIT = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
REFUSED = [  # (argv, where the output goes, message)
    *[(TAGS + ["{out}"], where, message) for where, message in (
        ("clone", "not ignored by git"), ("download", "choose a folder outside it"),
        ("link output", "choose a folder outside it"))],
    *[(["tune", *step, *TUNE], "clone", "not ignored by git") for step in (["grid"], ["fit", "--all"], ["select"])],
    (["tune", "fit", "--all", *TUNE], "download", "inside the benchmark download"),
    (BASELINES + ["--export", "{out}"], "clone", "--export {out} is inside a clone"),
    (BASELINES + ["--export", "{out}"], "download", "is inside the benchmark download"),
    (BASELINES + ["--export", "{out}"], "link output", "--export {out} " + IN_LINKED),
    (BASELINES + ["--save", "{out}.json"], "download", "is inside the benchmark download"),
    (BASELINES + ["--save", "{out}.json"], "link output", "--save {out}.json " + IN_LINKED),
]


def destination(where, tmp_path, root):
    """--out in a clone where git does not ignore, in the download or the link output."""
    if where == "clone":
        return fakes.make_clone(tmp_path / "clone", ["/runs/"]) / "out"
    return (root if where == "download" else fakes.linked_dir(root)) / "x"


def tree(folder):
    """Every path under `folder` (links not followed), with the size of each file."""
    return {path: path.lstat().st_size if path.is_file() else None for path in folder.rglob("*")}


@pytest.mark.parametrize("argv, where, message", [
    pytest.param(*row, marks=[GIT] if row[1] == "clone" else [],
                 id=f"{' '.join(arg for arg in row[0][:2] if arg[0] not in '-{')} {row[0][-2]} {row[1]}")
    for row in REFUSED])
def test_outputs_are_refused_before_any_work(root, tmp_path, capsys, monkeypatch, fake_embedder, argv, where,
                                             message):
    """Outputs naming users or quoting private text: refused before the embedder loads or a config is scored."""
    monkeypatch.setattr(tune, "score", lambda *args, **kwargs: pytest.fail("scored"))
    monkeypatch.setattr(baselines, "score", lambda *args, **kwargs: pytest.fail("scored"))
    values = {"root": root, "linked": fakes.linked_dir(root),
              "profiles": fakes.write_own_profiles(Benchmark(root), tmp_path / "profiles"),
              "out": destination(where, tmp_path, root)}
    before = tree(tmp_path)
    code, out, err = textprefbench(capsys, *[arg.format(**values) for arg in argv])
    assert code == 2 and out == "" and message.format(**values) in err, err
    assert fake_embedder == [] and tree(tmp_path) == before


@GIT
def test_outputs_in_a_clone_go_where_git_ignores(root, tmp_path, capsys, fake_embedder):
    """New tag folders are 0700 and their files 0600."""
    clone = fakes.make_clone(tmp_path / "clone", ["/runs/"])
    profiles = fakes.write_own_profiles(Benchmark(root), tmp_path / "profiles")
    code, _, err = textprefbench(capsys, "tags", "--data", root, "--linked", fakes.linked_dir(root), "--profiles",
                                 profiles, "--dataset", "amazon_x", "--out", clone / "runs" / "T")
    assert code == 0, err
    assert stat.S_IMODE((clone / "runs" / "T" / "amazon_x").stat().st_mode) == 0o700
    assert stat.S_IMODE(tags.tags_path(clone / "runs" / "T", "amazon_x", "test").stat().st_mode) == 0o600
    code, _, err = textprefbench(capsys, "baselines", "random", "--data", root, "--export", clone / "runs" / "scores")
    assert code == 0 and any((clone / "runs" / "scores").rglob("*.parquet")), err
    fit = ["--data", root, "--method", "popularity", "--dataset", "amazon_x"]
    code, _, err = textprefbench(capsys, "tune", "fit", "--all", *fit, "--out", clone / "runs" / "study")
    assert code == 0, err


@pytest.mark.needs_file_modes
@pytest.mark.parametrize("flags", [[], ["--save-predictions"]])
def test_an_unwritable_study_folder_stops_before_scoring(root, tmp_path, capsys, monkeypatch, flags):
    """Results already there are reused; a dataset without them is refused before its fit."""
    argv = ["tune", "fit", "--all", "--data", root, "--method", "popularity", "--out", tmp_path / "study", *flags]
    assert textprefbench(capsys, *argv, "--dataset", "amazon_x")[0] == 0
    monkeypatch.setattr(tune, "score", lambda *args, **kwargs: pytest.fail("scored"))
    folder = tmp_path / "study" / "popularity"
    folder.chmod(0o555)
    try:
        assert textprefbench(capsys, *argv, "--dataset", "amazon_x")[0] == 0
        code, _, err = textprefbench(capsys, *argv)
    finally:
        folder.chmod(0o700)
    assert code == 2 and "is not a folder this user can write" in err, err


def test_grid_checks_profiles_and_tags_before_printing(root, tmp_path, capsys, fake_embedder):
    """Tags of other profiles, and own profiles that miss users, are refused by `grid` as `fit` would refuse them."""
    linked, bench = fakes.linked_dir(root), Benchmark(root)
    own, fewer = (fakes.write_own_profiles(bench, tmp_path / "own"),
                  fakes.write_own_profiles(bench, tmp_path / "fewer", drop=1))
    for name, profiles in (("published", None), ("fewer", fewer)):
        extra = [] if profiles is None else ["--profiles", profiles, "--allow-missing-profiles"]
        assert textprefbench(capsys, "tags", "--data", root, "--linked", linked, *extra, "--out",
                             tmp_path / name)[0] == 0
    base = ["tune", "grid", "--data", root, "--out", tmp_path / "study"]
    for method in ("mlp", "tag_overlap"):
        code, out, err = textprefbench(capsys, *base, "--profiles", own, "--tags", tmp_path / "published",
                                       "--method", method)
        assert code == 2 and out == "" and "were derived from other profiles than own profiles" in err
        code, out, err = textprefbench(capsys, *base, "--profiles", fewer, "--tags", tmp_path / "fewer",
                                       "--method", method)
        assert code == 2 and out == "" and "own profiles cover" in err and "--allow-missing-profiles" in err
        code, out, err = textprefbench(capsys, *base, "--profiles", fewer, "--tags", tmp_path / "fewer",
                                       "--method", method, "--allow-missing-profiles")
        assert code == 0 and all("--allow-missing-profiles" in line for line in out.splitlines()), err
    code, out, err = textprefbench(capsys, *base, "--tags", tmp_path / "fewer", "--method", "mlp")
    assert code == 2 and out == "" and "other profiles than the published profiles" in err


def test_grid_refuses_a_dataset_directory_without_item_tags(root, tmp_path, capsys):
    """A dataset directory may have no item_tags table: the tag methods need --tags before any command is printed."""
    copy = shutil.copytree(root, tmp_path / "no-tags")
    manifest = json.loads((copy / "MANIFEST.json").read_text())
    rel = datasets.table_path("amazon_x", "item_tags", "items")
    del manifest["files"][rel]
    (copy / rel).unlink()
    (copy / "MANIFEST.json").write_text(json.dumps(manifest))
    for method in ("mlp", "tag_overlap"):
        code, out, err = textprefbench(capsys, "tune", "grid", "--data", copy, "--dataset", "amazon_x", "--method",
                                       method, "--out", tmp_path / "study")
        assert code == 2 and out == "" and "has no item_tags table for amazon_x" in err and "--tags DIR" in err, err


def test_train_tuning_needs_the_train_tags_only(root, tmp_path, capsys, fake_embedder):
    """`tune grid` and `tune fit` fit on train; `tune select` fits on test and asks for its tags."""
    linked, bench = fakes.linked_dir(root), Benchmark(root)
    own = fakes.write_own_profiles(bench, tmp_path / "own")
    assert textprefbench(capsys, "tags", "--data", root, "--linked", linked, "--profiles", own, "--out",
                         tmp_path / "tags", "--split", "train", "--dataset", "amazon_x")[0] == 0
    inputs = ["--data", root, "--profiles", own, "--tags", tmp_path / "tags", "--out", tmp_path / "study",
              "--dataset", "amazon_x"]
    code, out, err = textprefbench(capsys, "tune", "grid", *inputs, "--method", "tag_overlap")
    assert code == 0 and len(out.splitlines()) == 1, err
    code, out, err = textprefbench(capsys, "tune", "fit", *inputs, "--method", "tag_overlap", "--all")
    assert code == 0 and out.startswith("amazon_x tag_overlap "), err
    code, out, err = textprefbench(capsys, "tune", "select", *inputs, "--method", "tag_overlap")
    assert code == 2 and "item_tags-test" in err and "--split test" in err, err


def test_fit_commands_name_the_commit_of_a_branch(root, tmp_path, capsys):
    """A grid of --revision main prints the commit it found, which an offline job can check against --data."""
    import argparse

    from textprefbench.cli import study

    args = argparse.Namespace(revision="main", offline=True, linked=None, profiles=None, tags=None,
                              out=tmp_path / "o", allow_missing_profiles=False, seed=0, threads=0, ties="average",
                              save_predictions=False)
    bench = argparse.Namespace(root=root, revision="a" * 40)
    argv = study._fit_argv(args, bench, "amazon_x", tune.grid("popularity"))
    assert argv[argv.index("--revision") + 1] == "a" * 40 and "--offline" in argv


def test_collect_names_the_users_of_a_sampled_run():
    """A text run made with --max-users is summarised over its sample: its cells say how many users that is."""
    from textprefbench.baselines import Scored
    from textprefbench.cli import study

    def row(method, n_users, mean):
        result = {"n_users": n_users, **{metric: {"mean": mean} for metric in tune.REPORT_METRICS}}
        return Scored(method, "amazon_x", "test", None, None, {}, result)

    table = study._table([row("cf-120", 500, 0.5), row("text_mine", 100, 0.6)], ["amazon_x"])
    assert "| cf-120 | 0.5000 |" in table and "| text_mine | 0.6000 (100 users) |" in table
    assert "(N users): a mean over fewer users" in table
    assert "users" not in study._table([row("cf-120", 500, 0.5)], ["amazon_x"])


@pytest.mark.needs_file_modes
def test_a_folder_that_holds_no_dataset_is_not_read(root, tmp_path, capsys):
    """Folders and files `evaluate` and `collect` never read (logs, other splits) do not stop them."""
    study, run, preds = tmp_path / "study", tmp_path / "run", tmp_path / "preds"
    fit_and_select(capsys, root, study, "popularity", "--save-predictions")
    stub_run(capsys, root, run)
    preds.mkdir()
    shutil.copy(next((study / "popularity" / "amazon_x" / "train").glob("*.parquet")), preds / "amazon_x.parquet")
    for name in ("part-0-of-1.log", "part-0-of-1.tar.gz", "part-1-of-x"):
        (run / "amazon_x" / "test" / name).write_text("not a shard")
    hidden = [run / "logs", run / "amazon_x" / "logs", preds / "private", run / "amazon_x" / "train" / "part-0-of-1",
              preds / "amazon_x" / "logs", preds / "goodreads_x" / "logs", preds / "amazon_x" / "test"]
    for folder in hidden:
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0)
    try:
        found = [textprefbench(capsys, "evaluate", run, "--data", root),
                 textprefbench(capsys, "evaluate", preds, "--data", root, "--split", "train", "--partial"),
                 textprefbench(capsys, "evaluate", preds, "--data", root, "--split", "train", "--partial",
                               "--dataset", "amazon_x"),
                 textprefbench(capsys, "tune", "collect", "--data", root, "--out", study, "--runs",
                               f"text_stub={run}", "--save", tmp_path / "study.json")]
    finally:
        for folder in hidden:
            folder.chmod(0o700)
    assert [code for code, _, _ in found] == [0, 0, 0, 0], [err for _, _, err in found]


def test_collect_says_when_only_the_runs_were_found(root, tmp_path, capsys):
    """A --out without selections (a wrong folder, say) is named, not silently empty."""
    run = tmp_path / "run"
    stub_run(capsys, root, run)
    code, out, err = textprefbench(capsys, "tune", "collect", "--data", root, "--out", tmp_path / "wrong", "--runs",
                                   f"text_stub={run}")
    assert code == 0 and "| text_stub |" in out
    assert f"nothing selected under {tmp_path / 'wrong'}: run `textprefbench tune select` first (only the --runs " \
           "rows follow)" in err


@pytest.mark.parametrize("argv, code, message", [
    (["grid", "--profiles", "{profiles}", "--method", "mlp"], 2, "need own item tags"),
    *[(["grid", "--parts", "2", *methods], 2, ("link rebuild amazon_x --raw RAW --out DIR`", "--linked DIR"))
      for methods in ([], ["--method", "popularity", "--method", "cf_default"])],  # cf grids read the link's pool
    (["grid", "--method", "popularity"], 0, ""),
    (["grid", "--linked", "{partial}", "--method", "cf"], 2,
     f"has no {datasets.table_path('amazon_x', 'interactions', 'pool')}"),
    (["fit", "--method", "popularity", "--all", "--threads", "-1"], 2, "integer >= 0"),
    (["select", "--method", "popularity", "--threads", "-1"], 2, "integer >= 0"),
    (["fit", "--method", "cf", "--all"], 2, "link rebuild"),  # cf reads the pool of a link output
    (["fit", "--method", "popularity", "--config", "popularity-0"], 2, "has no config"),
    (["fit", "--method", "popularity"], 2, "one of the arguments --config --part --all is required"),
    (["select", "--method", "popularity"], 2, "1 of 1 configs of popularity on amazon_x have no train result"),
    (["collect"], 1, "nothing selected"),
    (["fit", "--method", "popularity", "--all", "--allow-missing-profiles"], 2, "is for own profiles"),
])
def test_tune_step_refusals(root, tmp_path, capsys, small_grids, argv, code, message):
    partial = shutil.copytree(fakes.linked_dir(root), tmp_path / "partial")  # a link output without the pool
    (partial / datasets.table_path("amazon_x", "interactions", "pool")).unlink()
    values = {"profiles": fakes.write_own_profiles(Benchmark(root), tmp_path / "profiles"), "partial": partial}
    found, out, err = textprefbench(capsys, "tune", argv[0], "--data", root, "--out", tmp_path / "o",
                                    *[arg.format(**values) for arg in argv[1:]])
    assert found == code and all(part in err for part in ((message,) if isinstance(message, str) else message)), err
    assert out == "" or code == 0


def test_select_with_default_caps_after_a_fit_with_the_default_cap(root, tmp_path, capsys, baselines_extra):
    """`tune select` defaults to both caps: one without train results is skipped, none at all is an error."""
    inputs = ["--data", root, "--linked", fakes.linked_dir(root), "--out", tmp_path / "study", "--dataset",
              "amazon_x", "--method", "cf_default"]
    code, _, err = textprefbench(capsys, "tune", "select", *inputs)
    assert code == 2 and "1 of 1 configs of cf_default-100000 on amazon_x have no train result" in err
    assert "or pass --partial, or choose the training caps to select with --max-interactions" in err
    code, _, err = textprefbench(capsys, "tune", "select", *inputs, "--partial")
    assert code == 2 and "no config of cf_default-100000 on amazon_x has a train result" in err
    assert "--max-interactions (this grid's: 100000)" in err
    assert textprefbench(capsys, "tune", "fit", *inputs, "--all")[0] == 0
    code, out, err = textprefbench(capsys, "tune", "select", *inputs)
    assert code == 0, err
    assert "amazon_x cf_default-100000: no train result, skipped" in err and "amazon_x cf_default-1000000:" in out
    code, _, err = textprefbench(capsys, "tune", "select", *inputs, "--max-interactions", "100000")
    assert code == 2 and "1 of 1 configs of cf_default-100000 on amazon_x have no train result" in err
