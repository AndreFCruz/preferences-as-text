"""Dataset names, splits, the table layout of a download, and the writer of dataset directories.

Any directory written by `write_dataset` opens as a `Benchmark`; dataset names are not limited to `DATASETS`, but
start with a source (`amazon_…`, `goodreads_…`).
"""
from __future__ import annotations

import contextlib
import difflib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import fileio
from textprefbench.errors import InputError, IntegrityError

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import pyarrow as pa

DATASETS = ("amazon_movies_tv", "amazon_toys_games", "amazon_digital_music", "goodreads_fantasy_paranormal",
            "goodreads_history_biography", "goodreads_mystery_thriller_crime")
SPLITS = ("test", "train")
SOURCES = ("amazon", "goodreads")
LAYER = {"item_metadata": "item_metadata", "item_text": "review_text", "profiler_inputs": "review_text"}  # else "core"

# Columns every writer of a core table must provide (others may follow), with their Arrow types.
COLUMNS: Mapping[str, Mapping[str, str]] = {
    "candidates": {"user_id": "string", "item_id": "string", "label": "int8"},
    "profiles": {"user_id": "string", "profile_text": "string", "tags": "list<element: string>",
                 "writer_model": "string"},
    "history": {"user_id": "string", "item_id": "string"},
    "items": {"item_id": "string", "rating_count": "int32"},
    "item_tags": {"item_id": "string", "vocabulary": "string", "tags": "list<element: string>"},
    "item_descriptions": {"item_id": "string", "description": "string"},
    "item_metadata": {"item_id": "string", "text_concise": "string"},  # the full benchmark has more columns
    "cooccurrences": {"item_id": "string", "other_item_id": "string", "n_users": "int32"},
}
COMPRESSION_LEVEL = 9  # zstd; fixed writer settings: content, not bytes, matches the benchmark
ROW_GROUP_SIZE = 65_536
LOCK = ".MANIFEST.lock"  # held by the writer of root/MANIFEST.json: a dataset writer, a download (`hub.download`)
LOCK_TIMEOUT = 3600.0  # seconds to wait for another writer of the same root
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


def source_of(dataset: str) -> str:
    """The source of a dataset name: its prefix before the first "_"."""
    source, _, rest = dataset.partition("_")
    if source not in SOURCES or not rest or not _NAME.fullmatch(dataset):
        close = difflib.get_close_matches(dataset, DATASETS, n=3)
        hint = f"did you mean {', '.join(close)}?" if close else f"names start with {' or '.join(SOURCES)}_"
        raise InputError(f"unknown dataset {dataset!r}: {hint}")
    return source


def select(names: Sequence[str] | None, present: Sequence[str], where: object) -> list[str]:
    """`names` without repeats, in the order given (all of `present` if none); InputError with close matches for a
    name not in `present` (`where`: what holds them, in the message)."""
    if not names:
        return list(present)
    chosen = list(dict.fromkeys(names))
    for name in chosen:
        if name not in present:
            close = difflib.get_close_matches(name, present, n=3)
            hint = f"did you mean {', '.join(close)}?" if close else f"present: {', '.join(present) or 'none'}"
            raise InputError(f"{where} has no dataset {name!r}: {hint}")
    return chosen


def check_split(split: str, what: str = "split") -> None:
    """InputError unless `split` is one of SPLITS; `what` names it in the message ("split", "vocabulary")."""
    if split not in SPLITS:
        raise InputError(f"unknown {what} {split!r}: use {' or '.join(SPLITS)}")


def training_splits(split: str) -> list[str]:
    """The splits whose users the benchmark MLP trains on when it evaluates `split`."""
    return ["train", "test"] if split == "test" else ["train"]


def link_command(task: str, dataset: str, out: object = None) -> str:
    """The `textprefbench link` command that writes the tables of `task` for `dataset` into `out` (DIR if None), in
    backticks, for messages; RAW stands for the folder of the upstream files."""
    return f"`textprefbench link {task} {dataset} --raw RAW --out {'DIR' if out is None else out}`"


def table_path(dataset: str, table: str, split: str) -> str:
    """Path of a table inside a download: "data/<layer>/<dataset>/<table>/<split>.parquet"."""
    for part in (dataset, table, split):
        if not _NAME.fullmatch(part):
            raise InputError(f"invalid name {part!r}: use lower-case letters, digits, '_', '.' and '-'")
    return f"data/{LAYER.get(table, 'core')}/{dataset}/{table}/{split}.parquet"


def user_order_path(dataset: str, split: str) -> str:
    """Path of the sampling order of a split's profiles inside a download."""
    table_path(dataset, "profiles", split)
    return f"linking/keys/{dataset}/user_order_{split}.npy"


def write_parquet(arrow: pa.Table, where) -> None:
    """Write `arrow` as Parquet with the benchmark's writer settings."""
    import pyarrow.parquet as pq

    pq.write_table(arrow, where, compression="zstd", compression_level=COMPRESSION_LEVEL, row_group_size=ROW_GROUP_SIZE)


def read_parquet(path, columns: Sequence[str] | None = None) -> pa.Table:
    """The Parquet file `path` (its `columns`, all if None) as written: pyarrow before 27 adds columns it infers from
    `key=value` folder names in the path (Hive partitions), such as `k=5/`."""
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=None if columns is None else list(columns), partitioning=None)


def is_string_type(arrow_type: pa.DataType) -> bool:
    """string, large_string or string_view."""
    import pyarrow as pa

    return pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type) or pa.types.is_string_view(arrow_type)


def is_list_type(arrow_type: pa.DataType) -> bool:
    """list, large_list or fixed_size_list."""
    import pyarrow as pa

    return pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type)


def read_own(path: Path, fix: str) -> pa.Table:
    """The own table at `path`; InputError (naming `fix`) for a file that is not a Parquet table. A failed system call
    (`fileio.failed_call`: not a bad table) passes unchanged."""
    try:
        arrow = read_parquet(path).replace_schema_metadata(None)  # no index from pandas metadata
    except (OSError, ValueError) as error:
        if fileio.failed_call(error):
            raise
        raise InputError(f"{path} is not a Parquet table ({error}): {fix}") from None
    return without_string_view(arrow)


def check_own(arrow: pa.Table, path: Path, table: str, *, what: str, empty: str) -> None:
    """InputError unless `arrow` (of `path`) has the COLUMNS[table] (`what` names such a table) and rows ("has no
    `empty`"), as text or lists of text without missing values, and a value of its own in every row of the first."""
    import pyarrow.compute as pc

    columns = COLUMNS[table]
    if missing := [name for name in columns if name not in arrow.column_names]:
        raise InputError(f"{path} lacks the column {', '.join(missing)}: {what} has {', '.join(columns)}")
    if not arrow.num_rows:
        raise InputError(f"{path} has no {empty}")
    check_text_types(arrow, path, columns)
    lists = [name for name, kind in columns.items() if kind.startswith("list")]
    key = next(iter(columns))
    if arrow.column(key).null_count or pc.count_distinct(arrow.column(key)).as_py() != arrow.num_rows:
        raise InputError(f"{path}: every row needs its own {key}")
    for name in lists:
        if arrow.column(name).null_count or pc.list_flatten(arrow.column(name)).null_count:
            raise InputError(f"{path}: {name} must be lists of text, without missing values")


def check_text_types(arrow: pa.Table, where: object, columns: Mapping[str, str]) -> None:
    """InputError unless the text and text-list columns of `columns` (COLUMNS kinds) that `arrow` has are of those
    types. The type found is not named: the fields of a mapping column are its keys, which may be private text."""
    for name in sorted(set(columns) & set(arrow.column_names), key=lambda name: (columns[name] != "string", name)):
        kind = arrow.schema.field(name).type  # text columns first
        if columns[name] == "string" and not is_string_type(kind):
            raise InputError(f"{where}: {name} must be text")
        if columns[name].startswith("list") and not (is_list_type(kind) and is_string_type(kind.value_type)):
            raise InputError(f"{where}: {name} must be lists of text")


class TableFolder:
    """A folder of own tables (`llm.profiles.ProfileSet`, `tags.TagSet`), each read once while its file stays the same
    (`fileio.content_key`). `refusal`: the message for a root that is not a folder."""

    refusal = "{root} is not a folder"

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise InputError(self.refusal.format(root=self.root))
        self._read: dict[tuple, tuple[tuple | None, pa.Table, str]] = {}  # content key, table, digest

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self.root)!r})"

    def _table(self, key: tuple, path: Path, read: Callable[[Path], pa.Table], missing: Callable[[], str]
               ) -> tuple[pa.Table, str]:
        """(`read(path)`, its `identity.table_digest`), kept under `key`; InputError `missing()` without the file."""
        from textprefbench import identity  # which imports this module

        if not path.exists():
            raise InputError(missing())
        version = fileio.content_key(path, path.stat())
        if version is None or (found := self._read.get(key)) is None or found[0] != version:
            arrow = read(path)
            found = self._read[key] = version, arrow, identity.table_digest(arrow)
        return found[1], found[2]


def without_string_view(arrow: pa.Table) -> pa.Table:
    """The table with text columns written as string_view (pyarrow's Utf8View) read as large_string, and lists of
    them as lists of large_string; the table digest treats both alike."""
    import pyarrow as pa

    fields = []
    for field in arrow.schema:
        kind = field.type
        if pa.types.is_string_view(kind):
            kind = pa.large_string()
        elif is_list_type(kind) and pa.types.is_string_view(kind.value_type):
            kind = pa.large_list(pa.large_string())
        fields.append(field.with_type(kind))
    schema = pa.schema(fields)
    return arrow if schema.equals(arrow.schema) else arrow.cast(schema)


def is_permutation(order: np.ndarray, n: int) -> bool:
    """Whether `order` is a 1-D integer array holding each of range(n) once: a valid user_order."""
    import numpy as np

    return order.ndim == 1 and np.issubdtype(order.dtype, np.integer) and np.array_equal(np.sort(order), np.arange(n))


def write_dataset(root: Path, dataset: str, tables: Mapping[tuple[str, str], pd.DataFrame], *,
                  user_order: Mapping[str, np.ndarray] | None = None) -> Path:
    """Write the DataFrames `tables` ((table, split) -> frame) in the benchmark's layout and add them to
    `root/MANIFEST.json`; returns `root`.

    Columns get canonical Arrow types (`to_arrow`), so the content does not depend on the pandas version. Each
    split's `user_order` (default `arange`) is written with its profiles table. A file that exists with the same
    content is kept with its entry, so digests do not change; one with other content is refused, never overwritten.
    Concurrent writers of one `root` take turns (LOCK). Dataset directories hold source user ids and review text:
    folders are 0700 and files 0600.
    """
    root = Path(root)
    check_destination(root, dataset, tables)
    orders = dict(user_order or {})
    if unknown := sorted(set(orders) - {split for table, split in tables if table == "profiles"}):
        raise InputError(f"user_order for {', '.join(unknown)} needs the profiles table of that split in the same call")
    # Converted and compared first, so that a mistake leaves the directory as it was.
    contents, described = {}, {}
    for (table, split), frame in sorted(tables.items()):
        rel = table_path(dataset, table, split)
        contents[rel] = arrow = to_arrow(frame, table, where=rel)
        described[rel] = {"rows": arrow.num_rows, "columns": {field.name: str(field.type) for field in arrow.schema},
                          "dataset": dataset, "table": table, "split": split}
        if table == "profiles":
            contents[user_order_path(dataset, split)] = _check_order(orders.get(split), arrow.num_rows, dataset, split)
    fileio.make_private_dirs(root)
    with manifest_lock(root):
        manifest = _read_manifest(root / "MANIFEST.json")
        for rel, content in contents.items():
            if (root / rel).exists() and not _same_content(root / rel, content):
                raise InputError(f"{root / rel} exists with other content: move it away or write the dataset elsewhere")
        for rel, content in contents.items():
            path = root / rel
            if not path.exists():
                fileio.write_private(path, lambda temporary: _write(content, temporary))
            entry = {"bytes": path.stat().st_size, "sha256": fileio.sha256_file(path)}
            if manifest["files"].get(rel, {}).get("sha256") != entry["sha256"]:
                manifest["files"][rel] = entry | described.get(rel, {})
        manifest["files"] = dict(sorted(manifest["files"].items()))
        fileio.write_json_atomic(root / "MANIFEST.json", manifest)
    return root


def _write(content: pa.Table | np.ndarray, path: Path) -> None:
    import numpy as np

    if isinstance(content, np.ndarray):
        with open(path, "wb") as file:  # np.save adds .npy to a name
            np.save(file, content, allow_pickle=False)
    else:
        write_parquet(content, path)


def check_destination(root: Path, dataset: str, tables: Iterable[tuple[str, str]], *,
                      flag: str = "the dataset directory") -> None:
    """The checks of `write_dataset` for the (table, split) keys `tables` in `root` (`flag` in errors): a known
    dataset, a private and writable folder, no foreign MANIFEST.json. A script that runs paid or long work before its
    write calls it first."""
    source_of(dataset)
    root = Path(root)
    fileio.check_private(root, flag, "write it elsewhere")
    _read_manifest(root / "MANIFEST.json")
    for rel in [LOCK, *(table_path(dataset, *key) for key in tables)]:
        fileio.check_private(root / rel, "", "write it elsewhere", file=True, git_ignored=False)


def _same_content(path: Path, content: pa.Table | np.ndarray) -> bool:
    """Whether the file at `path` holds `content`: bytes may differ, by writer version or zstd build, where content
    does not. Tables: the schema and `identity.table_digest`."""
    import numpy as np

    from textprefbench import identity  # which imports this module

    try:
        if isinstance(content, np.ndarray):
            existing = np.load(path, allow_pickle=False)
            return existing.dtype == content.dtype and np.array_equal(existing, content)
        existing = read_parquet(path)
        return (existing.schema.remove_metadata().equals(content.schema)
                and (existing.equals(content) or identity.table_digest(existing) == identity.table_digest(content)))
    except (ValueError, TypeError):  # another kind of file, or a column type without digest
        return False


def manifest_lock(root: Path, *, waiting: str | None = None) -> contextlib.AbstractContextManager[None]:
    """`fileio.lock` of `root/LOCK`, held by the writers of `root/MANIFEST.json`."""
    return fileio.lock(root / LOCK, timeout=LOCK_TIMEOUT, waiting=waiting)


def parse_manifest(raw: bytes, path: Path) -> dict:
    """The MANIFEST.json `path` read as `raw`: IntegrityError unless a "files" mapping of paths inside its folder to
    entries with a byte count and a SHA-256."""
    try:
        manifest = json.loads(raw)
        if all(entry["bytes"] >= 0 and entry["sha256"] and not Path(rel).is_absolute() and ".." not in Path(rel).parts
               for rel, entry in manifest["files"].items()):
            return manifest
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    raise IntegrityError(f"{path} is not a benchmark MANIFEST.json: download the benchmark again, or write the dataset "
                         "to another directory")


def _read_manifest(path: Path) -> dict:
    """The MANIFEST.json of a dataset directory to write; empty if there is none."""
    return parse_manifest(path.read_bytes(), path) if path.exists() else {"files": {}}


def to_arrow(frame: pd.DataFrame, table: str | None = None, *, where: str = "table") -> pa.Table:
    """The DataFrame as an Arrow table with canonical column types (strings as `string`, lists as `list<element: …>`)
    and no pandas metadata. A core `table` needs its COLUMNS; integer columns and columns without values are cast to
    the declared type. Errors name `where` and the column, never a value: it may be a source id or private text."""
    import pyarrow as pa

    declared = COLUMNS.get(table or "", {})
    if missing := [name for name in declared if name not in frame.columns]:
        raise InputError(f"{where} needs the columns {', '.join(missing)}")
    columns = {}
    for name in frame.columns:
        try:
            columns[name] = _column(frame[name], declared.get(name), f"{where}: column {name}")
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
            raise InputError(f"{where}: the values of column {name} do not fit {declared.get(name, 'one type')}"
                             ) from None
    return pa.table(columns)


def _column(values: pd.Series, declared: str | None, where: str) -> pa.Array:
    """The column with its `declared` type (a COLUMNS name), else its canonical type."""
    import pyarrow as pa

    column = pa.array(values, from_pandas=True)
    if declared is None:
        return column.cast(_canonical_type(column.type, where))
    target = pa.list_(pa.field("element", pa.string())) if declared.startswith("list") else pa.type_for_alias(declared)
    if not (_only_missing(column.type) or pa.types.is_integer(column.type) and pa.types.is_integer(target)
            or _canonical_type(column.type, where) == target):
        raise InputError(f"{where} must be {declared}")
    return column.cast(target)


def _only_missing(arrow_type: pa.DataType) -> bool:
    """Whether `arrow_type` is inferred from no value: null, or lists of null."""
    import pyarrow as pa

    while is_list_type(arrow_type):
        arrow_type = arrow_type.value_type
    return pa.types.is_null(arrow_type)


def _canonical_type(arrow_type: pa.DataType, where: str) -> pa.DataType:
    import pyarrow as pa

    if pa.types.is_dictionary(arrow_type):
        arrow_type = arrow_type.value_type
    if is_string_type(arrow_type):
        return pa.string()
    if is_list_type(arrow_type):
        return pa.list_(pa.field("element", _canonical_type(arrow_type.value_type, where)))
    if pa.types.is_null(arrow_type):
        raise InputError(f"{where} holds only missing values: give it a dtype")
    return arrow_type


def _check_order(order, n_rows: int, dataset: str, split: str) -> np.ndarray:
    """The sampling order, a permutation of range(n_rows), as an unsigned integer array."""
    import numpy as np

    order = np.arange(n_rows) if order is None else np.asarray(order)
    if not is_permutation(order, n_rows):
        raise InputError(f"user_order of {dataset} {split} must be a permutation of range({n_rows}), the profile rows")
    return order.astype("uint16" if n_rows <= 1 << 16 else "uint32")
