"""What defines a run's benchmark inputs: canonical JSON, file and table digests, known manifests.

A run records, per dataset and split, the digests of the files and prompts it uses (`Benchmark.inputs`), never the
digest of MANIFEST.json as a whole: a commit that only adds result rows changes MANIFEST.json but no input. Runs of
prefs-bench 0.1-0.3 recorded only that MANIFEST digest; `resolve_inputs` maps it to file digests through the current
download or `resources/known_manifests.json`.

`table_digest` hashes a table's content (format `tpb-table-v1`), so that a link output verifies under any pyarrow,
pandas or zstd version, row-group size or writer.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets, fileio
from textprefbench.errors import InputError, TextPrefBenchError

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

PAIR_INPUTS = ("candidates", "user_order", "public_users")  # what evaluate compares: they fix pairs and labels
LINKED_UNKNOWN = "linked:unknown"  # items of a legacy linked run whose item text digest this package cannot know
USERS_UNKNOWN = "ids:unknown"  # public_users of a legacy run on other profiles or another user_order
TABLE_FORMAT = "tpb-table-v1"
BLOCK_ROWS = 1 << 20  # rows per block of the table digest: a constant of the format
CANONICAL_NAN = 0x7FF8000000000000  # the bits every NaN is hashed as


def canonical_json(value) -> bytes:
    """UTF-8 JSON with sorted keys and no spaces: equal values give equal bytes. NaN and infinity are refused."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def uses_user_order(task: str, max_users: int | None, users: str = "sample", linked: bool = False) -> bool:
    """Whether user_order decides a run's users or what they are asked, so that it is one of the run's inputs: it
    samples the users of a score run (`max_users`), orders and shards those of a profile run, and maps the rows of a
    link output's profiler inputs to public users. Not for a score run of all users, nor for a profile run of a
    dataset directory's profiler inputs in file order (`users` "profiler_inputs")."""
    if task == "profile":
        return users == "sample" or linked
    return max_users is not None


def saved_uses_user_order(run: dict, inputs: Mapping) -> bool:
    """`uses_user_order` of a saved shard run.json with its resolved `inputs`: a profile run without published
    profiles took the profiler inputs in file order, of a link output if their digest is "linked:"."""
    task = run.get("task", "score")
    by_file = task == "profile" and inputs.get("profiles") is None
    return uses_user_order(task, run.get("max_users"), "profiler_inputs" if by_file else "sample",
                           str(inputs.get("profiler_inputs")).startswith("linked:"))


def ids_digest(ids: Iterable[str]) -> str:
    """"ids:" + the hex SHA-256 of the canonical JSON of a list of ids, in order (names no id)."""
    return "ids:" + hashlib.sha256(canonical_json([str(value) for value in ids])).hexdigest()


def inputs_sha256(inputs: Mapping) -> str:
    """Hex SHA-256 of the canonical JSON of a run's inputs."""
    return hashlib.sha256(canonical_json(dict(inputs))).hexdigest()


def differing(saved: Mapping, current: Mapping, keys: Iterable[str] | None = None) -> list[str]:
    """Sorted names among `keys` (default: the keys of both) whose values differ; a missing key counts as None."""
    names = set(saved) | set(current) if keys is None else set(keys)
    return sorted(name for name in names if saved.get(name) != current.get(name))


# --- table digest --------------------------------------------------------------------------------------------


def table_digest(table: pa.Table | Path) -> str:
    """"tpb-table-v1:<hex>": a digest of a table's column names, column types and values, in order.

    Independent of compression, row groups, chunking, writer and pandas metadata, list field names, dictionary
    encoding and integer or float width; column names, column order and row order are content. A Parquet file is
    read one column block (1,048,576 rows) at a time; its digest is kept per process while the file stays the same.

    Layout: sha256 over b"tpb-table-v1\\0", u64 rows, u32 columns; per column its length-prefixed name and type tag
    ("string", "int", "float", "bool", "list<tag>"), then per block one validity byte per row and the values: int
    as int64, float as float64 (null as 0, every NaN as one bit pattern), bool as uint8, string as int64 byte
    lengths then the UTF-8 bytes, list as int64 lengths then the block's child values encoded the same way (validity,
    then values). Nulls count as 0, "" or an empty list. All integers little-endian. Other types (uint64, dates,
    timestamps, structs, …) are TypeError.
    """
    if not isinstance(table, (str, os.PathLike)):
        arrow = table
        return _digest_columns(arrow.num_rows, arrow.schema, lambda name: _blocks(arrow.column(name).chunks))
    return fileio.digest_once(Path(table), _file_digest)


def _file_digest(path: Path) -> str:
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as file:
        return _digest_columns(
            file.metadata.num_rows, file.schema_arrow,
            lambda name: _blocks(batch.column(0) for batch in file.iter_batches(BLOCK_ROWS, columns=[name])))


def _digest_columns(rows: int, schema: pa.Schema, column_blocks: Callable[[str], Iterator[pa.Array]]) -> str:
    names = schema.names
    if len(set(names)) != len(names):
        raise TypeError("table_digest: column names must be unique")
    tags = [_tag(field.type) for field in schema]  # every type is checked before any data is read
    digest = hashlib.sha256(TABLE_FORMAT.encode() + b"\0" + struct.pack("<QI", rows, len(names)))
    for name, field, tag in zip(names, schema, tags):
        digest.update(_prefixed(name.encode()) + _prefixed(tag.encode()))
        for block in column_blocks(name):
            for part in _encode(block, field.type):
                digest.update(part)
    return f"{TABLE_FORMAT}:{digest.hexdigest()}"


def _prefixed(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


def _tag(arrow_type: pa.DataType) -> str:
    import pyarrow as pa

    types = pa.types
    is_string = datasets.is_string_type
    if is_string(arrow_type) or types.is_dictionary(arrow_type) and is_string(arrow_type.value_type):
        return "string"
    if types.is_integer(arrow_type) and arrow_type != pa.uint64():
        return "int"
    if types.is_floating(arrow_type):
        return "float"
    if types.is_boolean(arrow_type):
        return "bool"
    if datasets.is_list_type(arrow_type):
        return f"list<{_tag(arrow_type.value_type)}>"
    # without the fields of a struct: those of a mapping column are its keys, which may be private text
    raise TypeError(f"table_digest: unsupported column type {str(arrow_type).partition('<')[0]}")


def _blocks(chunks: Iterable[pa.Array]) -> Iterator[pa.Array]:
    """The chunks regrouped into arrays of exactly BLOCK_ROWS rows (the last one shorter)."""
    import pyarrow as pa

    pending: list[pa.Array] = []
    size = 0
    for chunk in chunks:
        while len(chunk):
            take = min(len(chunk), BLOCK_ROWS - size)
            pending.append(chunk.slice(0, take))
            chunk, size = chunk.slice(take), size + take
            if size == BLOCK_ROWS:
                yield pa.concat_arrays(pending)
                pending, size = [], 0
    if size:
        yield pa.concat_arrays(pending)


def _encode(array: pa.Array, arrow_type: pa.DataType) -> Iterator[bytes]:
    """Validity bytes, then the values of one block (see table_digest)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    if array.null_count:
        yield array.is_valid().to_numpy(zero_copy_only=False).astype(np.uint8).tobytes()
    else:
        yield b"\1" * len(array)
    if not len(array):  # e.g. the child values of a block of empty lists
        return
    tag = _tag(arrow_type)
    if tag == "int":
        yield array.cast(pa.int64()).fill_null(0).to_numpy().astype("<i8", copy=False).tobytes()
    elif tag == "float":
        values = array.cast(pa.float64()).fill_null(0).to_numpy(zero_copy_only=False).astype("<f8")
        bits = values.view("<u8").copy()
        bits[np.isnan(values)] = CANONICAL_NAN
        yield bits.tobytes()
    elif tag == "bool":
        yield array.fill_null(False).to_numpy(zero_copy_only=False).astype(np.uint8).tobytes()
    elif tag == "string":
        strings = array.cast(pa.large_string()).fill_null("")
        offsets = np.frombuffer(strings.buffers()[1], dtype="<i8")[strings.offset:strings.offset + len(strings) + 1]
        yield np.diff(offsets).astype("<i8", copy=False).tobytes()
        if len(strings) and offsets[-1] > offsets[0]:
            yield memoryview(strings.buffers()[2])[offsets[0]:offsets[-1]].tobytes()
    else:  # a list: lengths, then the child values of the block
        lists = array.cast(pa.large_list(arrow_type.value_type))
        yield pc.list_value_length(lists).fill_null(0).to_numpy().astype("<i8", copy=False).tobytes()
        yield from _encode(lists.flatten(), arrow_type.value_type)


# --- known manifests and link references -----------------------------------------------------------------------


@functools.cache
def _resource(name: str) -> dict:
    return json.loads(resources.files("textprefbench").joinpath("resources", name).read_text(encoding="utf-8"))


def known_manifest(manifest_sha256: str) -> dict | None:
    """What `resources/known_manifests.json` holds of the MANIFEST.json with this SHA-256, None if unknown:
    `revisions`, the commits that hold it (oldest first; none for the copy of the open-weight runs), and `files`, the
    SHA-256 by path of the files a run reads (the same in every known one)."""
    known = _resource("known_manifests.json")
    if manifest_sha256 not in known["manifests"]:
        return None
    return {"revisions": list(known["manifests"][manifest_sha256]), "files": dict(known["files"])}


def link_reference(manifest_in_sha256: str | None) -> dict | None:
    """`resources/link_reference.json` (digests and row counts of the full-benchmark tables) if it was built for the
    download whose linking/local/MANIFEST.json.in has this SHA-256, else None."""
    reference = _resource("link_reference.json")
    return reference if reference["manifest_in_sha256"] == manifest_in_sha256 else None


# --- inputs of saved runs ------------------------------------------------------------------------------------


def resolve_inputs(run: dict, bench: Benchmark) -> dict:
    """The inputs of a saved shard run.json: its own `inputs`, or, for prefs-bench 0.1-0.3 runs, the ones its
    `benchmark_manifest_sha256` stands for (the current download's MANIFEST.json, else a known one)."""
    if "inputs" in run:
        return dict(run["inputs"])
    from textprefbench.text import prompts

    dataset, split, manifest = (run.get(name) for name in ("dataset", "split", "benchmark_manifest_sha256"))
    if not (dataset and split and manifest):
        raise InputError("a run.json records neither its inputs nor its dataset, split and benchmark manifest: start "
                         "again in another run folder")
    if manifest == bench.manifest_sha256():
        files = {rel: entry["sha256"] for rel, entry in bench.manifest["files"].items()}
    elif (known := known_manifest(manifest)) is not None:
        files = known["files"]
    else:
        raise InputError(f"the run.json of {dataset} {split} names benchmark manifest {manifest[:12]}, unknown to "
                         "textprefbench: upgrade the package, or pass --data with the copy it was run with")
    candidates, order, profiles, descriptions = rels = (
        datasets.table_path(dataset, "candidates", split), datasets.user_order_path(dataset, split),
        datasets.table_path(dataset, "profiles", split), datasets.table_path(dataset, "item_descriptions", "items"))
    if missing := [rel for rel in rels if rel not in files]:
        raise InputError(f"the run.json of {dataset} {split}: benchmark manifest {manifest[:12]} has no {missing[0]}; "
                         "pass --data with the copy it was run with")
    # its users were sampled from the published profiles: the download's if both files are the download's
    same = all(files[rel] == bench.manifest["files"].get(rel, {}).get("sha256") for rel in (order, profiles))
    linked = run.get("items") == "linked text and reviews"
    return {"candidates": "sha256:" + files[candidates],
            "user_order": "sha256:" + files[order] if run.get("max_users") is not None else None,
            "public_users": bench.input_digest(dataset, "public_users", split) if same else USERS_UNKNOWN,
            "profiles": "sha256:" + files[profiles],
            "items": _linked_items(bench, dataset) if linked else "sha256:" + files[descriptions],
            "prompt": prompts.PROMPTS_V1[datasets.source_of(dataset), "score"]}


def _linked_items(bench: Benchmark, dataset: str) -> str:
    """The `items` input of a prefs-bench run on linked item text, which that runner checked against the reference:
    its table digest, or LINKED_UNKNOWN without one (the run then evaluates but does not resume)."""
    try:
        digest = bench.link_reference(dataset, "item_text", "items")["digest"]
    except TextPrefBenchError:
        digest = None
    return "linked:" + digest if digest else LINKED_UNKNOWN
