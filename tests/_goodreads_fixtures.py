"""Tiny Goodreads fixture DB for end-to-end tests of the Goodreads evaluation script.

Builds, in a temporary directory, the tables ``reviews_and_interactions_<g>``, ``books_<g>``,
``book_genres_initial`` and ``book_authors`` (enough for ``GoodreadsDB`` and
``UserInteractionsEvalDataSplit``) and the profile JSONs of the evaluation users.

Everything is deterministic (fixed seeds), so the same DB is rebuilt in every
test session.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

GENRE = "test_genre"
INTERACTIONS_TABLE = f"reviews_and_interactions_{GENRE}"
BOOKS_TABLE = f"books_{GENRE}"

N_BOOKS = 90            # rows of books_<g>
N_BOOKS_READ = 70       # the first 70 books can have interactions
N_USERS = 50

# Split/eval settings small enough for the fixture.
EVAL_PARAMS: dict[str, Any] = {
    "eval_min_profile_reviews": 2,
    "eval_min_profile_review_len": 20,
    "eval_min_eval_nonreview_ratings": 3,
    "data_label_prevalence": 0.2,
    "data_shuffle_users": True,
    "data_sampling_strategy": "popularity_weighted",
    "data_popularity_weighted_temperature": 1.2,
    "data_filter_users_without_profiles": True,
    "model_iterations": 5,
    "model_factors": 4,
    "model_regularization": 0.01,
    "model_alpha": 2.0,
}
# review_count_baseline takes no model_* kwargs
POPULARITY_EVAL_PARAMS: dict[str, Any] = {k: v for k, v in EVAL_PARAMS.items() if not k.startswith("model_")}
SPLIT_KWARGS: dict[str, Any] = dict(
    test_frac=0.1,
    validation_frac=0.1,
    n_test_users=4,
    n_validation_users=4,
    seed=123,
)

_TZ = timezone(timedelta(hours=-7))
_BASE_DATE = datetime(2012, 1, 1, 10, 0, 0, tzinfo=_TZ)

INTERACTION_COLUMNS = [
    "user_id", "book_id", "review_id", "is_read", "rating",
    "date_added", "date_updated", "read_at", "started_at",
    "date_added_dt", "date_updated_dt", "read_at_dt", "started_at_dt",
    "review_text", "n_votes", "n_comments",
]


def user_id(i: int) -> str:
    """32-hex user id (like the dump's), in a non-sequential sort order."""
    return hashlib.md5(f"user-{i}".encode()).hexdigest()


def book_id(k: int) -> str:
    """Numeric book ids of varying length, so string order != numeric order."""
    return str(7 * k * k + 3)


def _raw_date(dt: datetime | None) -> str | None:
    return dt.strftime("%a %b %d %H:%M:%S %z %Y") if dt is not None else None


def _dt_date(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    s = dt.strftime("%Y-%m-%d %H:%M:%S %z")
    return s[:-2] + ":" + s[-2:]


def _date_fields(added: datetime, updated: datetime, read_at: datetime | None,
                 started_at: datetime | None) -> dict[str, str | None]:
    return {
        "date_added": _raw_date(added), "date_updated": _raw_date(updated),
        "read_at": _raw_date(read_at), "started_at": _raw_date(started_at),
        "date_added_dt": _dt_date(added), "date_updated_dt": _dt_date(updated),
        "read_at_dt": _dt_date(read_at), "started_at_dt": _dt_date(started_at),
    }


def _interaction_rows(rng: np.random.RandomState) -> list[dict[str, Any]]:
    rows = []
    for i in range(N_USERS):
        n = 6 + (i % 9)
        books = rng.choice(N_BOOKS_READ, size=n, replace=False)
        for j, k in enumerate(books):
            added = _BASE_DATE + timedelta(days=37 * i + 3 * j, hours=j)
            started = added + timedelta(days=1)
            read_at = started + timedelta(days=2 + (j % 4))
            updated = read_at + timedelta(hours=5 + j)
            if j < 3:
                text = f"A long review by user {i} about book {int(k)}: " + "insightful prose " * 3
            elif j % 2 == 0:
                text = "ok"
            else:
                text = None
            rows.append({
                "user_id": user_id(i), "book_id": book_id(int(k)), "review_id": f"r{i:03d}-{j:02d}",
                "is_read": 1, "rating": int(1 + (i + j) % 5),
                **_date_fields(added, updated, read_at, started),
                "review_text": text, "n_votes": int((i * j) % 7), "n_comments": int(j % 3),
            })
    return rows


def build_fixture_db(db_path: Path) -> dict[str, Any]:
    """Create the fixture SQLite DB at ``db_path``; return a small summary."""
    rows = _interaction_rows(np.random.RandomState(20261103))

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Books, genres and authors
    cur.execute(f"""CREATE TABLE {BOOKS_TABLE} (
        book_id TEXT, work_id TEXT, title TEXT, description TEXT, average_rating REAL,
        ratings_count INTEGER, text_reviews_count INTEGER, language_code TEXT, country_code TEXT,
        num_pages INTEGER, publication_day TEXT, publication_month TEXT, publication_year INTEGER,
        authors_json TEXT, popular_shelves_json TEXT, similar_books_json TEXT, isbn TEXT, isbn13 TEXT,
        url TEXT, image_url TEXT, format TEXT, series TEXT)""")
    cur.execute("CREATE TABLE book_genres_initial (book_id TEXT, genres_json TEXT)")
    cur.execute("CREATE TABLE book_authors (author_id TEXT, name TEXT, average_rating REAL, ratings_count INTEGER)")
    for k in range(N_BOOKS):
        bid = book_id(k)
        cur.execute(
            f"INSERT INTO {BOOKS_TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (bid, f"w{k}", f"Book {k}", f"Description of book {k}. " * 3, 3.0 + (k % 20) / 10.0,
             10 + (k * 37) % 500, 5 + k % 11, "eng", "US", 100 + k, "1", "2", 1990 + k % 30,
             json.dumps([{"author_id": f"a{k % 12}", "role": ""}]),
             json.dumps([{"name": "history", "count": 10 + k}]), json.dumps([]),
             None, None, None, None, None, None),
        )
        cur.execute("INSERT INTO book_genres_initial VALUES (?, ?)",
                    (bid, json.dumps({"history, historical fiction, biography": 10 + k})))
    for a in range(12):
        cur.execute("INSERT INTO book_authors VALUES (?, ?, ?, ?)", (f"a{a}", f"Author {a}", 3.9, 100 + a))

    # Interactions
    cur.execute(f"""CREATE TABLE {INTERACTIONS_TABLE} (
        user_id TEXT, book_id TEXT, review_id TEXT, is_read INTEGER, rating INTEGER,
        date_added TEXT, date_updated TEXT, read_at TEXT, started_at TEXT,
        date_added_dt DATETIME, date_updated_dt DATETIME, read_at_dt DATETIME, started_at_dt DATETIME,
        review_text TEXT, n_votes INTEGER, n_comments INTEGER)""")
    cur.executemany(
        f"INSERT INTO {INTERACTIONS_TABLE} VALUES ({','.join('?' * len(INTERACTION_COLUMNS))})",
        [tuple(r[c] for c in INTERACTION_COLUMNS) for r in rows],
    )
    conn.commit()
    conn.close()
    return {"n_interaction_rows": len(rows), "n_read_books": len({r["book_id"] for r in rows})}


# ---------------------------------------------------------------------------
# Split and profiles
# ---------------------------------------------------------------------------

def construct_split(db_path: Path, **overrides):
    """The split of the evaluation scripts (``construct_eval_data_split``) on the fixture DB."""
    from generate_goodreads_user_preferences import construct_eval_data_split

    kwargs = dict(SPLIT_KWARGS)
    kwargs.update(overrides)
    return construct_eval_data_split(
        db_path=db_path,
        users_table=None,
        interactions_table=INTERACTIONS_TABLE,
        books_table=BOOKS_TABLE,
        authors_table="book_authors",
        eval_params=dict(EVAL_PARAMS),
        **kwargs,
    )


def write_profiles(eval_data_split, path: Path, eval_split: str) -> Path:
    """Write a profile JSON (the shape of ``SerializedUserProfiles``)."""
    users = (eval_data_split.test_users_profile_data if eval_split == "test"
             else eval_data_split.val_users_profile_data)
    data = {}
    for u in users:
        rids = [it.review_id for it in u.get_interactions_sorted()]
        data[u.get_user_id()] = {
            "user_id": u.get_user_id(), "text_profile": f"Profile of {u.get_user_id()}", "tags": ["tag"],
            "interactions_used_for_text_profile": rids, "num_profile_interactions": len(rids),
        }
    path.write_text(json.dumps(data, indent=4, sort_keys=True))
    return path


def run_eval(*, db_path: Path, results_dir: Path, model_name: str, eval_split: str, profiles_path: Path,
             eval_points_path: Path | None, n_train_interactions: int | None = None,
             eval_params: dict[str, Any] | None = None, **extra) -> dict[str, Any]:
    """Call ``run_goodreads_interactions_eval.run_evaluation`` on the fixture.

    Root-logger handlers added by the run are removed afterwards, so runs in
    one test session do not write into each other's log files.
    """
    import logging

    from run_goodreads_interactions_eval import run_evaluation

    root = logging.getLogger()
    handlers_before, level_before = list(root.handlers), root.level
    try:
        return run_evaluation(
            model_name=model_name, db_path=db_path, interactions_table=INTERACTIONS_TABLE, users_table=None,
            books_table=BOOKS_TABLE, authors_table="book_authors", n_eval_users=None,
            n_test_users=SPLIT_KWARGS["n_test_users"], n_validation_users=SPLIT_KWARGS["n_validation_users"],
            n_train_interactions=n_train_interactions,
            test_frac=SPLIT_KWARGS["test_frac"], validation_frac=SPLIT_KWARGS["validation_frac"],
            eval_split=eval_split, results_dir=results_dir, user_profiles_path=profiles_path,
            batch_size=100, seed=SPLIT_KWARGS["seed"], eval_params=dict(eval_params or EVAL_PARAMS),
            eval_points_path=eval_points_path, **extra,
        )
    finally:
        for h in list(root.handlers):
            if h not in handlers_before:
                root.removeHandler(h)
                h.close()
        root.setLevel(level_before)


_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")


def normalize(obj: Any, root: str) -> Any:
    """Replace the tmp root and the results-prefix timestamps (key order is kept)."""
    if isinstance(obj, dict):
        return {k: normalize(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize(v, root) for v in obj]
    if isinstance(obj, str):
        return _TIMESTAMP_RE.sub("<TS>", obj.replace(root, "<ROOT>"))
    return obj


def _collect_run(results_dir: Path, eval_stats: dict[str, Any], root: Path) -> dict[str, Any]:
    import pandas as pd

    preds = pd.read_csv(results_dir / f"{eval_stats['results_file_prefix']}_predictions.csv")
    return {
        "files": sorted(normalize(p.name, str(root)) for p in results_dir.iterdir()),
        "eval_stats": normalize(json.loads(json.dumps(eval_stats)), str(root)),
        "predictions": preds.to_dict(orient="list"),
    }


# The scenarios recorded in ``tests/golden/goodreads_eval_default_path.json`` on OpenBLAS's AVX-512 kernels;
# the AVX2 values of the ALS outputs are in ``goodreads_eval_default_path.openblas-haswell.json`` (recorded the
# same way with OPENBLAS_CORETYPE=Haswell). ``test_goodreads_eval_golden.py`` runs them again and compares with the
# golden of the BLAS kernel in use.
DEFAULT_SCENARIOS: list[dict[str, Any]] = [
    dict(name="cf_val_cap150", model_name="collaborative_filtering_baseline", eval_split="validation",
         n_train_interactions=150, eval_points="ep_validation.pkl"),
    dict(name="cf_val_full", model_name="collaborative_filtering_baseline", eval_split="validation",
         n_train_interactions=None, eval_points="ep_validation.pkl"),
    dict(name="pop_test_full", model_name="review_count_baseline", eval_split="test",
         n_train_interactions=None, eval_points="ep_test.pkl"),
    dict(name="cf_test_cap60", model_name="collaborative_filtering_baseline", eval_split="test",
         n_train_interactions=60, eval_points="ep_test.pkl"),
]


def prepare_inputs(root: Path) -> dict[str, Path]:
    """Fixture DB and the profile JSONs (as the profile step would write them)."""
    db_path = root / "fixture.db"
    build_fixture_db(db_path)
    split = construct_split(db_path)
    split.initialize_users_split()
    return {
        "db_path": db_path,
        "profiles_validation": write_profiles(split, root / "profiles_validation.json", "validation"),
        "profiles_test": write_profiles(split, root / "profiles_test.json", "test"),
        "split": split,
    }


def run_default_scenarios(root: Path) -> dict[str, Any]:
    """Run :data:`DEFAULT_SCENARIOS`; return the normalized outputs."""
    inputs = prepare_inputs(root)
    out = {}
    for sc in DEFAULT_SCENARIOS:
        rdir = root / sc["name"]
        rdir.mkdir()
        stats = run_eval(
            db_path=inputs["db_path"], results_dir=rdir, model_name=sc["model_name"], eval_split=sc["eval_split"],
            profiles_path=inputs[f"profiles_{sc['eval_split']}"], eval_points_path=root / sc["eval_points"],
            n_train_interactions=sc["n_train_interactions"],
            eval_params=POPULARITY_EVAL_PARAMS if "popularity" in sc["name"] or "pop_" in sc["name"] else None,
        )
        out[sc["name"]] = _collect_run(rdir, stats, root)
    return out
