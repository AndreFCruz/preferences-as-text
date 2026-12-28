"""The paper's source databases as DataFrames: `SourceTables`, read by `goodreads.load` and `amazon.load`.

Tables keep the field names of the upstream JSON Lines files (Goodreads books and interactions, Amazon Reviews 2023
metadata and reviews), except that the item key (`book_id`, `parent_asin`) is called `item_id` in both tables. Row
order is part of the data: the paper protocol (`paper_tooling.protocol`) makes its random draws in that order.
"""
from __future__ import annotations

import contextlib
import hashlib
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from textprefbench import fileio
from textprefbench.datasets import SOURCES
from textprefbench.errors import InputError
from textprefbench.text.render import REVIEW_COLUMNS


@dataclass(frozen=True)
class Fields:
    """The upstream fields of one source that the protocol reads. The review fields are those the renderer reads
    (`textprefbench.text.render.REVIEW_COLUMNS`)."""
    text: str                       # review text; a review is a profile review when long enough
    date: str                       # review date (pandas datetime; missing sorts first)
    votes: str                      # votes that rank an item's community reviews
    popularity: tuple[str, ...]     # item popularity: the first non-missing of these item fields, else 0
    discard: tuple[str, ...]        # fields cleared when the split discards a review's text


FIELDS: Mapping[str, Fields] = {
    "goodreads": Fields(*REVIEW_COLUMNS["goodreads"], popularity=("ratings_count", "text_reviews_count"),
                        discard=("review_text",)),
    "amazon": Fields(*REVIEW_COLUMNS["amazon"], popularity=("rating_number",), discard=("text", "title")),
}


@dataclass(frozen=True, eq=False)
class SourceTables:
    """One category of a source database.

    `interactions`: one row per interaction with `user_id`, `item_id`, `review_id` (unique), `rating` and the
    source's text and date fields (`FIELDS`); users in order of first appearance, each user's rows in source order
    (the protocol sorts them by date, stably). `items`: the catalogue, one row per `item_id`, in catalogue order,
    with the popularity fields. `authors`: Goodreads author_id -> name (empty for Amazon).
    """
    source: str
    category: str
    interactions: pd.DataFrame
    items: pd.DataFrame
    authors: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise InputError(f"unknown source {self.source!r}: use one of {', '.join(SOURCES)}")
        fields = FIELDS[self.source]
        _require_columns(self.interactions,
                         ("user_id", "item_id", "review_id", "rating", fields.text, fields.date, fields.votes),
                         f"{self.source} interactions")
        _require_columns(self.items, ("item_id", *fields.popularity), f"{self.source} items")
        for column in ("user_id", "item_id", "review_id"):
            if self.interactions[column].isna().any():
                raise InputError(f"{self.source} interactions have rows without {column}: drop them in the loader")
        if self.interactions["review_id"].duplicated().any():
            raise InputError(f"{self.source} interactions repeat a review_id: every interaction needs its own id")
        if self.items["item_id"].isna().any() or self.items["item_id"].duplicated().any():
            raise InputError(f"{self.source} items need one row per item_id")
        if not self.interactions["item_id"].isin(self.items["item_id"]).all():
            raise InputError(f"{self.source} interactions name items missing from the catalogue: load the items "
                             "of every interaction")

    @property
    def fields(self) -> Fields:
        return FIELDS[self.source]

    def popularity(self) -> np.ndarray:
        """Popularity per catalogue row (float64): the first non-missing popularity field, else 0."""
        values = pd.Series(np.nan, index=self.items.index, dtype="float64")
        for column in reversed(self.fields.popularity):
            numbers = pd.to_numeric(self.items[column], errors="coerce").astype("float64")
            values = numbers.where(numbers.notna(), values)
        if np.isinf(values.to_numpy()).any() or (values < 0).any():
            raise InputError(f"{self.source} items have negative or infinite popularity counts: fix the source table")
        return values.fillna(0.0).to_numpy(dtype="float64")


def _require_columns(frame: pd.DataFrame, columns, what: str) -> None:
    if missing := [c for c in columns if c not in frame.columns]:
        raise InputError(f"{what} have no column {', '.join(missing)}: load the upstream fields")


def local_copy(db_path: Path | str, tmp_dir: Path | str | None, *, refresh: bool = False) -> Path:
    """`db_path`, or its copy in `tmp_dir`, for file systems without locks. The copy, readable by its owner alone, is
    reused while the source keeps the size and modification time recorded in `<copy>.source`. `refresh`: copy
    again."""
    db_path = Path(db_path).expanduser()
    if not db_path.is_file():
        raise InputError(f"{db_path} is not a database file: pass the path of the source database")
    if tmp_dir is None:
        return db_path
    source = db_path.resolve()
    key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    copy = Path(tmp_dir).expanduser() / f"{db_path.stem}-{key}{db_path.suffix}"
    stamp = copy.with_name(copy.name + ".source")
    fileio.check_private(copy.parent, "the temporary folder", "set TMPDIR to another one")
    version = f"{source}\n{source.stat().st_size}\n{source.stat().st_mtime_ns}\n"
    if refresh or not copy.is_file() or not stamp.is_file() or stamp.read_text() != version:
        stamp.unlink(missing_ok=True)
        fileio.write_private(copy, lambda partial: shutil.copyfile(source, partial))
        fileio.write_private(stamp, lambda partial: partial.write_text(version))
    return copy


@contextlib.contextmanager
def new_database(db_path: Path | str) -> Iterator[Path]:
    """A new source database at `db_path` (reviews and source user ids; a file there is refused): the block writes it
    at the path it gets, in a temporary folder next to it that only the owner can open; when the block ends without
    an error, the database (0600) takes its name. Refused in a clone of the repository that does not ignore the
    folder (`fileio.check_private`)."""
    path = Path(db_path).expanduser().resolve()
    fileio.check_private(path.parent, "--db-path", "write it elsewhere")
    if path.exists():
        raise InputError(f"{path} exists: write the database to a new path")
    fileio.make_private_dirs(path.parent)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as folder:
        new = Path(folder) / path.name
        yield new
        new.chmod(0o600)
        new.replace(path)


def object_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """Text columns as object arrays with None for missing values, on pandas 2 and 3 alike."""
    frame = frame.copy()
    for i, dtype in enumerate(frame.dtypes):
        if isinstance(dtype, pd.StringDtype) or dtype == object:
            column = frame.iloc[:, i].astype(object)
            frame.isetitem(i, column.where(column.notna(), None))
    return frame
