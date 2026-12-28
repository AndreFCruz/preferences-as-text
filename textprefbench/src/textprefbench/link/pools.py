"""Interactions of the pool users from the upstream files ([link] extra: DuckDB).

`pool.json` lists, per upstream file, its size, its number of records and a zlib-compressed bitmap (`pool-<i>.bin`)
with one bit per record, most significant bit first, marking the pool's records; padding bits are zero.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets
from textprefbench.errors import IntegrityError, require
from textprefbench.link import keys
from textprefbench.link.reviews import ITEM_FIELD
from textprefbench.sources import Sources

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

BATCH_ROWS = 131_072


def restore(bench: Benchmark, dataset: str, raw: Path) -> pa.Table:
    """user_id (source), source_item_id, rating (float32) of the pool, sorted by user and source item id."""
    import numpy as np
    import pyarrow as pa

    duckdb = require("duckdb", "link")
    sources = Sources(bench)
    spec = json.loads(bench.file(keys.key_path(dataset, "pool.json")).read_text(encoding="utf-8"))
    item = ITEM_FIELD[datasets.source_of(dataset)]
    sql = (f"SELECT user_id, {item} AS source_item_id, rating FROM read_json(?, format='newline_delimited', "
           f"compression='uncompressed', columns={{user_id: 'VARCHAR', {item}: 'VARCHAR', rating: 'FLOAT'}})")
    batches = []
    # The mask is applied before sorting; one file at a time and one thread keep record positions independent of
    # scheduling.
    with duckdb.connect(config={"threads": 1, "preserve_insertion_order": True}) as db:
        for part in spec["files"]:
            path = sources.path(raw, part["name"])
            packed = zlib.decompress(bench.file(keys.key_path(dataset, part["mask"])).read_bytes())
            mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).view(np.bool_)
            offset = 0
            relation = db.sql(sql, params=[str(path)])
            reader = getattr(relation, "to_arrow_reader", None) or relation.fetch_arrow_reader  # duckdb 2 / 1
            for batch in reader(BATCH_ROWS):
                chosen = mask[offset:offset + batch.num_rows]
                if chosen.any():
                    batches.append(batch.filter(pa.array(chosen)))
                offset += batch.num_rows
            if offset != part["rows"]:
                raise IntegrityError(f"{path} has {offset:,} records, the pool key {part['rows']:,}: check it with "
                                     "--recheck")
    schema = pa.schema([("user_id", pa.string()), ("source_item_id", pa.string()), ("rating", pa.float32())])
    table = pa.Table.from_batches([batch.cast(schema) for batch in batches], schema=schema)
    return table.sort_by([("user_id", "ascending"), ("source_item_id", "ascending")])
