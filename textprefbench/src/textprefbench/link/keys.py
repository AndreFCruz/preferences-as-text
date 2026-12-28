"""The linking keys of a download (`linking/keys/<dataset>/`), which locate the benchmark's rows in the upstream files.

- `item_keys.bin`: the first 16 bytes of SHA-256(source item id) of each public item, in items-table order;
- `item-lines.npz`: per upstream file, the lines of the items' metadata and community reviews;
- `profile_rows.parquet`: split, file and line of each profile review, in the full benchmark's row order;
- `user_order_<split>.npy`: full-benchmark row k (users sorted by source id) is the public user
  `profiles.user_id[order[k]]`.
"""
from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from textprefbench import datasets

if TYPE_CHECKING:
    import numpy as np
    import pyarrow as pa

    from textprefbench.data import Benchmark

KEY_BYTES = 16  # bytes of SHA-256(source item id) per public item in item_keys.bin


def key_path(dataset: str, name: str) -> str:
    """Path of a key file inside a download."""
    datasets.table_path(dataset, "items", "items")  # checks the dataset name
    return f"linking/keys/{dataset}/{name}"


def source_key(source_item_id: str) -> str:
    """The lookup key of a source item id: hex of the first KEY_BYTES bytes of its SHA-256. A lookup key, not a
    secret: an item id can be matched by guessing."""
    return hashlib.sha256(str(source_item_id).encode()).hexdigest()[:2 * KEY_BYTES]


def item_lookup(bench: Benchmark, dataset: str) -> dict[str, str]:
    """Lookup key (`source_key`) -> public item id, for every item of the dataset."""
    ids = bench.items(dataset).item_id.to_numpy(dtype=object)
    data = bench.file(key_path(dataset, "item_keys.bin")).read_bytes()
    return {data[k * KEY_BYTES:(k + 1) * KEY_BYTES].hex(): str(item) for k, item in enumerate(ids)}


def item_lines(bench: Benchmark, dataset: str) -> dict[str, np.ndarray]:
    """Upstream file name -> its encoded selected lines (`sources.read_lines`), by file name."""
    import numpy as np

    with np.load(bench.file(key_path(dataset, "item-lines.npz")), allow_pickle=False) as index:
        return {name: index[name] for name in sorted(index.files)}


def profile_rows(bench: Benchmark, dataset: str, split: str | None = None) -> pa.Table:
    """split, file, line of each profile review (lines 1-based), in the full benchmark's row order: each
    user's reviews oldest first, users sorted by source id, train split first; only `split`'s rows if given."""
    import pyarrow.compute as pc

    rows = datasets.read_parquet(bench.file(key_path(dataset, "profile_rows.parquet")),
                                 columns=["split", "file", "line"])
    if split is not None:
        datasets.check_split(split)
        rows = rows.filter(pc.equal(rows["split"], split))
    return rows
