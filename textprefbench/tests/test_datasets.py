import errno
import json
import os
import shutil
import stat
import subprocess
import sys
import time

import fakes
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from textprefbench import datasets, fileio
from textprefbench.errors import InputError, IntegrityError, RunStopped


def profiles(n=3):
    return pd.DataFrame({"user_id": [f"u{k}" for k in range(n)], "profile_text": ["likes x"] * n,
                         "tags": [["x", "y"]] * n, "writer_model": ["m"] * n})


def candidates():
    return pd.DataFrame({"user_id": ["u0", "u0", "u1", "u1"], "item_id": ["a1", "a2", "a1", "a3"],
                         "label": [1, 0, 0, 1]})


def manifest(root):
    return json.loads((root / "MANIFEST.json").read_text())["files"]


def test_source_of():
    assert datasets.source_of("amazon_movies_tv") == "amazon"
    assert datasets.source_of("goodreads_x") == "goodreads"
    with pytest.raises(InputError, match="did you mean amazon_movies_tv"):
        datasets.source_of("amazom_movies_tv")
    for name in ("yelp_x", "amazon", "amazon_", "Amazon_X", "amazon_x/../y"):
        with pytest.raises(InputError, match="unknown dataset"):
            datasets.source_of(name)


def test_table_path_layers():
    assert datasets.table_path("amazon_x", "candidates", "test") == "data/core/amazon_x/candidates/test.parquet"
    assert datasets.table_path("amazon_x", "item_text", "items") == "data/review_text/amazon_x/item_text/items.parquet"
    assert (datasets.table_path("amazon_x", "profiler_inputs", "train")
            == "data/review_text/amazon_x/profiler_inputs/train.parquet")
    assert (datasets.table_path("amazon_x", "item_metadata", "items")
            == "data/item_metadata/amazon_x/item_metadata/items.parquet")
    assert datasets.user_order_path("amazon_x", "test") == "linking/keys/amazon_x/user_order_test.npy"
    for parts in (("../x", "candidates", "test"), ("amazon_x", "a/b", "test"), ("amazon_x", "candidates", "")):
        with pytest.raises(InputError, match="invalid name"):
            datasets.table_path(*parts)


def test_link_command_is_a_complete_command(tmp_path):
    """The `textprefbench link` command that messages name has every required option."""
    import shlex

    from textprefbench import cli
    from textprefbench.sources import TASKS

    for task in TASKS:
        line = datasets.link_command(task, "amazon_x", tmp_path / "out").strip("`").replace("RAW", str(tmp_path))
        args = cli.build_parser("link").parse_args(shlex.split(line)[1:])
        assert (args.task, args.dataset, args.raw, args.out) == (task, "amazon_x", tmp_path, tmp_path / "out")


def test_write_dataset_layout_and_manifest(tmp_path):
    root = datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates(),
                                                         ("profiles", "test"): profiles()})
    files = manifest(root)
    assert list(files) == sorted(files)
    entry = files["data/core/amazon_x/candidates/test.parquet"]
    path = root / "data/core/amazon_x/candidates/test.parquet"
    assert entry == {"bytes": path.stat().st_size, "sha256": fileio.sha256_file(path), "rows": 4,
                     "columns": {"user_id": "string", "item_id": "string", "label": "int8"},
                     "dataset": "amazon_x", "table": "candidates", "split": "test"}
    assert files["data/core/amazon_x/profiles/test.parquet"]["columns"]["tags"] == "list<element: string>"
    parquet = pq.ParquetFile(path)
    assert parquet.schema_arrow.metadata is None  # no pandas metadata
    assert parquet.metadata.row_group(0).column(0).compression == "ZSTD"
    order = np.load(root / "linking/keys/amazon_x/user_order_test.npy")
    assert order.dtype == np.uint16 and order.tolist() == [0, 1, 2]
    assert files["linking/keys/amazon_x/user_order_test.npy"]["sha256"] == fileio.sha256_file(
        root / "linking/keys/amazon_x/user_order_test.npy")
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_dataset_directories_are_private(tmp_path):
    """Dataset directories hold source ids and review text: refused in a clone of the repository unless git ignores
    them; a new one is 0700 whatever the umask."""
    clone = fakes.make_clone(tmp_path / "clone", ["/data/"])
    with pytest.raises(InputError, match="the dataset directory .* not ignored by git: write it elsewhere or list it"):
        datasets.write_dataset(clone / "scratch", "amazon_x", {("candidates", "test"): candidates()})
    assert not (clone / "scratch").exists()
    previous = os.umask(0o022)
    try:
        datasets.write_dataset(clone / "data" / "x", "amazon_x", {("candidates", "test"): candidates()})
    finally:
        os.umask(previous)
    assert stat.S_IMODE((clone / "data" / "x").stat().st_mode) == 0o700
    written = clone / "data" / "x" / datasets.table_path("amazon_x", "candidates", "test")
    assert stat.S_IMODE(written.stat().st_mode) == 0o600 and stat.S_IMODE(written.parent.stat().st_mode) == 0o700


@pytest.mark.needs_file_modes
def test_check_destination_refuses_a_file_it_cannot_write(tmp_path):
    """A folder where a file of the write goes, or a folder that cannot be written on the way to it (also the directory,
    which gets the lock file and MANIFEST.json), is refused by the checks before the work, not by the write."""
    root = tmp_path / "out"
    table = root / datasets.table_path("amazon_x", "profiles", "test")
    table.mkdir(parents=True)
    with pytest.raises(InputError, match="profiles/test.parquet is a folder"):
        datasets.check_destination(root, "amazon_x", [("profiles", "test")])
    table.rmdir()
    for folder in (table.parent, root):
        folder.chmod(0o500)
        try:
            with pytest.raises(InputError, match=f"cannot write .*: {folder} is not a folder this user can write"):
                datasets.check_destination(root, "amazon_x", [("profiles", "test")])
            if folder != root:
                datasets.check_destination(root, "amazon_x", [("candidates", "test")])  # its folder is still missing
                with pytest.raises(InputError, match="is not a folder this user can write"):
                    fileio.write_private(table, lambda path: path.write_text("x"))
        finally:
            folder.chmod(0o700)
    datasets.check_destination(root, "amazon_x", [("profiles", "test")])


def test_conversion_errors_name_no_value():
    """Values, and the keys of a mapping, may be source ids or private text."""
    marker = "SYNTHETIC_MARKER"
    mixed = candidates().astype({"item_id": object})
    mixed.loc[0, "item_id"] = 123
    mixed.loc[1, "item_id"] = marker
    for frame, table, message in [
            (mixed, "candidates", "t: the values of column item_id do not fit string"),
            (candidates().assign(label=[1, 0, 0, 1234567]), "candidates",
             "t: the values of column label do not fit int8"),
            (profiles().assign(tags=[[{marker: 1}]] * 3), "profiles", "t: column tags must be list<element: string>")]:
        with pytest.raises(InputError) as raised:
            datasets.to_arrow(frame, table, where="t")
        assert str(raised.value) == message


@pytest.mark.parametrize("code, error", [(errno.ENOSPC, RunStopped), (errno.EACCES, InputError), (errno.EIO, OSError)])
def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch, code, error):
    """The error is `errors.unwritable` (a full disk: a rerun resumes), and a rerun keeps the tables written before."""
    write = datasets.write_parquet
    tables = {("candidates", "test"): candidates(), ("profiles", "test"): profiles()}

    def failing(arrow, path):
        write(arrow, path)
        if "test.parquet" in path.name and "profiles" in str(path):
            raise OSError(code, os.strerror(code), str(path))

    with monkeypatch.context() as patch:
        patch.setattr(datasets, "write_parquet", failing)
        with pytest.raises(error):
            datasets.write_dataset(tmp_path, "amazon_x", tables)
    assert not list(tmp_path.rglob("*.tmp")) and not (tmp_path / "MANIFEST.json").exists()
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    assert len(manifest(tmp_path)) == 3


CANDIDATES, PROFILES = ("candidates", "test"), ("profiles", "test")
REFUSED = [  # (dataset, tables, user_order, MANIFEST.json found, message): no id or profile text is named
    ("amazon_x", {CANDIDATES: candidates().assign(label=[1, 0, 300, 1])}, None, None,
     "column label do not fit int8"),
    ("amazon_x", {CANDIDATES: candidates().astype({"label": float})}, None, None,
     "column label must be int8"),
    ("amazon_x", {CANDIDATES: candidates().drop(columns="label")}, None, None, "needs the columns label"),
    ("amazon_x", {("extra", "test"): pd.DataFrame({"x": [None, None]})}, None, None, "only missing values"),
    ("amazon_x", {PROFILES: profiles().assign(extra=[[], [], []])}, None, None, "only missing values"),  # undeclared
    *[("amazon_x", {CANDIDATES: candidates().assign(**{column: values})}, None, None,
       rf"data/core/amazon_x/candidates/test.parquet: .*{column}")
      for column, values in [("item_id", ["a1", 2, "a1", "a3"]), ("label", [[1], 0, 0, 1]),
                             ("extra", [["a", 1], ["b"], [], ["c"]])]],
    *[("amazon_x", {CANDIDATES: candidates()}, None, text, "not a benchmark MANIFEST.json")
      for text in ["[]", "not json", '{"files": {"../x": {"bytes": 1, "sha256": "0"}}}', '{"files": {"x": {}}}']],
    ("movies", {CANDIDATES: candidates()}, None, None, "unknown dataset"),
    *[("amazon_x", {("profiles", "train"): profiles()}, {"train": np.array(order)}, None, "permutation of range")
      for order in ([0, 0, 1], [0, 1], [[0, 1, 2]], [0.0, 1.0, 2.0])],
    ("amazon_x", {CANDIDATES: candidates()}, {"test": [0, 1]}, None, "needs the profiles table"),
]


@pytest.mark.parametrize("dataset, tables, user_order, found, match", REFUSED)
def test_write_dataset_refusals(tmp_path, dataset, tables, user_order, found, match):
    if found is not None:
        (tmp_path / "MANIFEST.json").write_text(found)
    with pytest.raises((InputError, IntegrityError), match=match) as raised:
        datasets.write_dataset(tmp_path, dataset, tables, user_order=user_order)
    said = str(raised.value).replace(str(tmp_path), "")  # ids may be source ids: never named
    private = {value for frame in tables.values() for column in ("user_id", "item_id", "profile_text")
               if column in frame for value in frame[column] if isinstance(value, str)}
    assert not [value for value in private if value in said]
    assert not list(tmp_path.rglob("*.parquet")) and not list(tmp_path.rglob("*.tmp"))
    if found is None:
        assert not (tmp_path / "MANIFEST.json").exists()
    else:
        assert (tmp_path / "MANIFEST.json").read_text() == found


def test_declared_types_are_cast(tmp_path):
    wide = candidates().astype({"label": "int64"})
    datasets.write_dataset(tmp_path / "a", "amazon_x", {CANDIDATES: wide})
    assert manifest(tmp_path / "a")["data/core/amazon_x/candidates/test.parquet"]["columns"]["label"] == "int8"
    empty = pd.DataFrame({"user_id": pd.Series([], dtype=object), "item_id": pd.Series([], dtype=object)})
    datasets.write_dataset(tmp_path / "e", "amazon_x", {("history", "test"): empty})
    assert manifest(tmp_path / "e")["data/core/amazon_x/history/test.parquet"]["columns"] == {
        "user_id": "string", "item_id": "string"}


def test_columns_without_values_take_the_declared_type(tmp_path):
    no_tags = profiles().assign(tags=[[], [], []])
    datasets.write_dataset(tmp_path / "a", "amazon_x", {("profiles", "test"): no_tags})
    assert manifest(tmp_path / "a")["data/core/amazon_x/profiles/test.parquet"]["columns"]["tags"] == (
        "list<element: string>")
    assert pd.read_parquet(tmp_path / "a/data/core/amazon_x/profiles/test.parquet").tags.map(len).tolist() == [0] * 3
    missing = profiles().assign(tags=[None, [], None], profile_text=[None] * 3)
    arrow = datasets.to_arrow(missing, "profiles")
    assert str(arrow.schema.field("tags").type) == "list<element: string>" and arrow["tags"].null_count == 2
    assert str(arrow.schema.field("profile_text").type) == "string"


def test_extra_tables_and_columns_keep_their_types(tmp_path):
    items = pd.DataFrame({"item_id": ["a1", "a2"], "rating_count": np.array([3, 0], dtype=np.int64),
                          "rating_mean": [4.5, np.nan]})
    pool = pd.DataFrame({"user_id": ["p1"], "item_id": ["a1"], "rating": np.array([4.0], dtype=np.float32)})
    datasets.write_dataset(tmp_path, "goodreads_x", {("items", "items"): items, ("interactions", "pool"): pool})
    files = manifest(tmp_path)
    assert files["data/core/goodreads_x/items/items.parquet"]["columns"] == {
        "item_id": "string", "rating_count": "int32", "rating_mean": "double"}
    assert files["data/core/goodreads_x/interactions/pool.parquet"]["columns"]["rating"] == "float"


def test_user_order(tmp_path):
    datasets.write_dataset(tmp_path, "amazon_x", {("profiles", "train"): profiles()},
                           user_order={"train": np.array([2, 0, 1], dtype=np.int64)})
    assert np.load(tmp_path / "linking/keys/amazon_x/user_order_train.npy").tolist() == [2, 0, 1]


def test_datasets_share_one_manifest(tmp_path):
    datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates()})
    datasets.write_dataset(tmp_path, "goodreads_x", {("candidates", "test"): candidates()})
    assert {entry["dataset"] for entry in manifest(tmp_path).values()} == {"amazon_x", "goodreads_x"}


def rewrite_bytes(root, rel, **options):
    """Rewrite a table file with other writer settings (as another pyarrow or zstd build would) and record it in
    MANIFEST.json as that writer would have; returns the new entry."""
    path = root / rel
    pq.write_table(pq.read_table(path), path, **options)
    files = manifest(root)
    files[rel] |= {"bytes": path.stat().st_size, "sha256": fileio.sha256_file(path)}
    fileio.write_json_atomic(root / "MANIFEST.json", {"files": files})
    return files[rel]


def test_rewrite_keeps_a_file_with_the_same_content_and_other_bytes(tmp_path):
    items = pd.DataFrame({"item_id": ["a1", "a2"], "rating_count": [3, 0], "rating_mean": [4.5, np.nan],
                          "scores": [[1.0, np.nan], []]})
    tables = {("candidates", "test"): candidates(), ("profiles", "test"): profiles(), ("items", "items"): items}
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    rels = ["data/core/amazon_x/candidates/test.parquet", "data/core/amazon_x/items/items.parquet"]
    before = {rel: fileio.sha256_file(tmp_path / rel) for rel in rels}
    for rel in rels:
        rewrite_bytes(tmp_path, rel, compression="snappy", row_group_size=1)
    after = manifest(tmp_path)
    assert all(after[rel]["sha256"] != before[rel] for rel in rels)
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    assert manifest(tmp_path) == after  # file digests, and so run identities, do not change
    assert all(fileio.sha256_file(tmp_path / rel) == after[rel]["sha256"] for rel in rels)
    assert not list(tmp_path.rglob("*.tmp")) and not (tmp_path / datasets.LOCK).exists()


def test_rewrite_records_the_file_on_disk(tmp_path):
    tables = {("candidates", "test"): candidates()}
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    rel = "data/core/amazon_x/candidates/test.parquet"
    pq.write_table(pq.read_table(tmp_path / rel), tmp_path / rel, compression="snappy")
    (tmp_path / "MANIFEST.json").unlink()  # e.g. a directory whose MANIFEST.json was lost
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    entry = manifest(tmp_path)[rel]
    assert entry["sha256"] == fileio.sha256_file(tmp_path / rel)
    assert entry["rows"] == 4 and entry["table"] == "candidates"


@pytest.mark.parametrize("rewritten", [False, True])  # the tables' files rewritten with other bytes before, or not
@pytest.mark.parametrize("change, order, match", [
    ({}, [2, 0, 1], None),  # the same content: kept
    ({CANDIDATES: candidates().assign(label=[0, 1, 0, 1])}, [2, 0, 1], "candidates/test.parquet"),
    ({CANDIDATES: candidates().astype({"label": "int8"}).assign(extra=1)}, [2, 0, 1],
     "candidates/test.parquet"),
    ({PROFILES: profiles().assign(tags=[["x"]] * 3)}, [2, 0, 1], "profiles/test.parquet"),
    ({}, [1, 0, 2], "user_order_test.npy"),
])
def test_rewrite_refuses_other_content_and_names_the_table(tmp_path, rewritten, change, order, match):
    tables = {CANDIDATES: candidates(), PROFILES: profiles()}
    datasets.write_dataset(tmp_path, "amazon_x", tables, user_order={"test": [2, 0, 1]})
    if rewritten:
        for table in tables:
            rewrite_bytes(tmp_path, datasets.table_path("amazon_x", *table), compression="snappy")
    before = manifest(tmp_path)
    if match is None:
        datasets.write_dataset(tmp_path, "amazon_x", tables | change, user_order={"test": order})
    else:
        with pytest.raises(InputError, match=f"{match} exists with other content"):
            datasets.write_dataset(tmp_path, "amazon_x", tables | change, user_order={"test": order})
    assert manifest(tmp_path) == before and not list(tmp_path.rglob("*.tmp"))
    assert all(fileio.sha256_file(tmp_path / rel) == entry["sha256"] for rel, entry in before.items())
    assert np.load(tmp_path / "linking/keys/amazon_x/user_order_test.npy").tolist() == [2, 0, 1]


WRITER = """
import sys
from pathlib import Path
import pandas as pd
from textprefbench import datasets
root, names = Path(sys.argv[1]), sys.argv[2:]
for name in names:
    frame = pd.DataFrame({"user_id": [f"u{k}" for k in range(50)], "item_id": [name] * 50, "label": [0, 1] * 25})
    datasets.write_dataset(root, name, {("candidates", "test"): frame, ("history", "test"): frame[["user_id"]]
                                        .assign(item_id=name)})
"""


def writer(root, *names):
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.Popen([sys.executable, "-c", WRITER, str(root), *names], env=env)


def test_concurrent_writers_keep_every_manifest_entry(tmp_path):
    names = [[f"amazon_p{process}_{k}" for k in range(8)] for process in range(4)]
    processes = [writer(tmp_path, *group) for group in names]
    assert [process.wait(timeout=120) for process in processes] == [0] * 4
    files = manifest(tmp_path)
    on_disk = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.parquet"))
    assert sorted(files) == on_disk and len(on_disk) == 2 * 32
    assert not (tmp_path / datasets.LOCK).exists()


def test_a_writer_waits_for_the_lock(tmp_path):
    datasets.write_dataset(tmp_path, "goodreads_x", {("candidates", "test"): candidates()})
    with datasets.manifest_lock(tmp_path):
        process = writer(tmp_path, "amazon_w")
        time.sleep(3)  # long enough for the writer to reach the lock
        assert process.poll() is None and "data/core/amazon_w/candidates/test.parquet" not in manifest(tmp_path)
    assert process.wait(timeout=120) == 0
    assert {entry.get("dataset") for entry in manifest(tmp_path).values()} == {"goodreads_x", "amazon_w"}


@pytest.mark.benchmark
def test_real_core_tables_round_trip(benchmark_root, tmp_path):
    """write_dataset on one dataset's real core tables and user_order gives the benchmark's tables, schemas,
    MANIFEST columns and rows, and user_order bytes."""
    dataset = "goodreads_history_biography"
    reference = manifest(benchmark_root)
    rels = sorted(rel for rel, entry in reference.items()
                  if entry.get("dataset") == dataset and rel.startswith("data/core/"))
    assert len(rels) == 10
    tables = {(reference[rel]["table"], reference[rel]["split"]): pd.read_parquet(benchmark_root / rel) for rel in rels}
    orders = {split: np.load(benchmark_root / datasets.user_order_path(dataset, split)) for split in datasets.SPLITS}
    datasets.write_dataset(tmp_path, dataset, tables, user_order=orders)
    written = manifest(tmp_path)
    for rel in rels:
        mine, theirs = pq.read_table(tmp_path / rel), pq.read_table(benchmark_root / rel)
        assert mine.schema.remove_metadata().equals(theirs.schema.remove_metadata()), rel
        assert mine.equals(theirs), rel
        assert {key: written[rel][key] for key in ("rows", "columns", "dataset", "table", "split")} == {
            key: reference[rel][key] for key in ("rows", "columns", "dataset", "table", "split")}, rel
    for split in datasets.SPLITS:
        rel = datasets.user_order_path(dataset, split)
        assert (tmp_path / rel).read_bytes() == (benchmark_root / rel).read_bytes()
