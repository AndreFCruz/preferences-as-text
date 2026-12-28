"""Users, profile interactions and profiler inputs from the upstream files (full-benchmark layout and order)."""
from __future__ import annotations

from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets
from textprefbench.link.reviews import ProfileReview, profile_records
from textprefbench.text.render import profiler_input

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

ITEM_FIELDS = ("item_id", "text_concise", "categories", "creators", "main_category")  # read from item_metadata


def restore(bench: Benchmark, dataset: str, raw: Path, metadata: pa.Table,
            split: str | None = None) -> dict[tuple[str, str], pa.Table]:
    """(table, split) -> the full benchmark's users, profile_interactions and profiler_inputs tables of `split`
    (both if None).

    `metadata` is the dataset's item_metadata (`link.items.restore`). Rows are users sorted by source id, the
    profile items of each user oldest first."""
    import pyarrow as pa

    source = datasets.source_of(dataset)
    items = {row["item_id"]: row for row in metadata.select(list(ITEM_FIELDS)).to_pylist()}
    tables: dict[tuple[str, str], pa.Table] = {}
    for part, rows in groupby(profile_records(bench, dataset, raw, split), key=lambda review: review.split):
        ids, lists, inputs = [], [], []
        reviewed: list[ProfileReview] = []
        for user, group in groupby(rows, key=lambda review: review.source_user_id):
            entries = list(group)
            inputs.append(profiler_input(source, [(items[review.item_id], review.record) for review in entries]))
            ids.append(user)
            lists.append([review.item_id for review in entries])
            reviewed += entries
        tables["users", part] = pa.table({"user_id": pa.array(ids, pa.string()),
                                          "profile_item_ids": pa.array(lists, pa.list_(pa.field("element",
                                                                                                pa.string())))})
        tables["profiler_inputs", part] = pa.table({"user_id": pa.array(ids, pa.string()),
                                                    "profiler_input": pa.array(inputs, pa.string())})
        tables["profile_interactions", part] = pa.table({
            "user_id": pa.array([review.source_user_id for review in reviewed], pa.string()),
            "position": pa.array([review.position for review in reviewed], pa.int32()),
            "item_id": pa.array([review.item_id for review in reviewed], pa.string()),
            "rating": pa.array([review.record.get("rating") for review in reviewed], pa.float32())})
    return tables
