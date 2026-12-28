"""Item metadata and item text (with up to five community reviews) from the upstream files.

The lines come from `item-lines.npz`; rendering is `text.render`'s, which reproduces the release text (the full
benchmark's `item_metadata`, `text_full`) byte for byte.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets
from textprefbench.errors import IntegrityError
from textprefbench.link import keys
from textprefbench.link.reviews import ITEM_FIELD
from textprefbench.sources import Sources, read_lines
from textprefbench.text import render

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

AUTHORS, GENRES = "goodreads_book_authors.jsonl", "goodreads_book_genres_initial.jsonl"  # Goodreads context files


def metadata_schema() -> pa.Schema:
    """The columns of the full benchmark's item_metadata."""
    import pyarrow as pa

    strings = pa.list_(pa.field("element", pa.string()))
    return pa.schema([
        ("item_id", pa.string()), ("title", pa.string()), ("creators", strings), ("categories", strings),
        ("description", pa.string()), ("features", strings), ("price", pa.string()), ("main_category", pa.string()),
        ("publication_year", pa.int32()), ("publication_month", pa.int32()), ("num_pages", pa.int32()),
        ("text_concise", pa.string()),
    ])


def restore(bench: Benchmark, dataset: str, raw: Path) -> tuple[pa.Table, pa.Table, pa.Table]:
    """(item_metadata, item_text, item_source_ids) of the dataset's items, sorted by public item id;
    item_source_ids (item_id, source_item_id) covers these items only (a rebuild adds the pool-only ones)."""
    import pyarrow as pa

    source = datasets.source_of(dataset)
    lookup = keys.item_lookup(bench, dataset)
    lines = keys.item_lines(bench, dataset)
    sources = Sources(bench)

    def records(name: str):
        return read_lines(sources.path(raw, name), lines[name])

    context = {}
    if source == "goodreads":
        context = {"authors": {r["author_id"]: r["name"] for _, r in records(AUTHORS)},
                   "genres": {str(r["book_id"]): r["genres"] for _, r in records(GENRES)}}
    rendered: dict[str, render.RenderedItem] = {}
    source_ids: dict[str, str] = {}
    reviews: defaultdict[str, dict[int, str]] = defaultdict(dict)  # source id -> {rank: rendered community review}
    for name in sorted(set(lines) - {AUTHORS, GENRES}):
        for rank, record in records(name):
            sid = str(record[ITEM_FIELD[source]])
            if rank:
                reviews[sid][rank] = render.render_review(source, record)
            else:
                item = lookup[keys.source_key(sid)]
                source_ids[item], rendered[item] = sid, _render(source, record, sid, context)
    if len(rendered) != len(lookup):
        raise IntegrityError(f"{dataset}: the upstream files give {len(rendered)} of {len(lookup)} items: download "
                             "the linking part again")
    order = sorted(rendered)
    fields = [rendered[item].metadata | {"item_id": item, "text_concise": rendered[item].concise} for item in order]
    texts = [render.item_text(rendered[item], [text for _, text in sorted(reviews[source_ids[item]].items())])
             for item in order]
    return (pa.Table.from_pylist(fields, schema=metadata_schema()),
            pa.table({"item_id": pa.array(order, pa.string()), "text_full": pa.array(texts, pa.string())}),
            pa.table({"item_id": pa.array(order, pa.string()),
                      "source_item_id": pa.array([source_ids[item] for item in order], pa.string())}))


def _render(source: str, record: dict, sid: str, context: dict):
    if source == "amazon":
        return render.render_product(record)
    return render.render_book(record, context["authors"], context["genres"][sid])
