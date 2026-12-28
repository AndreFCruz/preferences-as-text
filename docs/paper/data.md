# Source data

New runs read two databases, built from the source files. [Rebuilding the tables and
figures](index.md#from-the-stored-results) needs neither, and the sources are not redistributed here.

| Database | Engine | Source |
|---|---|---|
| `amazon/amazon.db` | DuckDB | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io) (Hou et al., 2024) |
| `goodreads/goodreads.db` | SQLite | [Goodreads](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html) (Wan and McAuley, 2018; Wan et al., 2019) |

Run the commands from the repository root, after `export PAPER_DB_DIR="$PWD/databases"`. The folder needs a file
system with locks and space for the database and its temporary files. The databases hold reviews and source user ids:
they are readable by you alone, and in a clone they must be in a folder that git ignores, as `databases/` is. An
existing database is never overwritten.

## Amazon

Download the **raw** review and metadata files from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) and
decompress them into `downloads/amazon/`, as pairs `<Category>.jsonl` and `meta_<Category>.jsonl`. The paper used nine
categories in one database, because a product's `main_category` can differ from its source file (most Digital Music
products come from `CDs_and_Vinyl`):

```text
All_Beauty   Amazon_Fashion  Books          CDs_and_Vinyl  Digital_Music
Kindle_Store Movies_and_TV   Toys_and_Games Video_Games
```

```bash
python paper/scripts/tools/ingest_amazon_data.py --data-dir downloads/amazon \
    --db-path "${PAPER_DB_DIR:?}/amazon/amazon.db"
```

The script loads every pair in the folder. The jobs keep the products whose `main_category` is Movies & TV (369,202
items), Toys & Games (715,483) or Digital Music (761,559). Reviews join products on `parent_asin`, only verified
purchases count, and of several reviews of one product by a user the latest counts.

## Goodreads

The [authors of the Goodreads Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html) allow academic use
only and ask users not to redistribute the data or use it commercially. Download the nine files of
[goodreads_urls.txt](https://github.com/AndreFCruz/preferences-as-text/blob/main/paper/paper_tooling/sources/goodreads_urls.txt)
to `downloads/goodreads/`, as `.json.gz` or extracted as `.json` or `.jsonl`.

```bash
python paper/scripts/tools/ingest_goodreads_data.py --data-dir downloads/goodreads \
    --db-path "${PAPER_DB_DIR:?}/goodreads/goodreads.db"
```

For one genre, add e.g. `--genres history_biography`: it needs that genre's books and interactions and the three shared
files (authors, initial genres, deduplicated reviews). Allow several GB of temporary space.

The script keeps books with descriptions of at least 500 characters, and interactions with a positive rating, a read
flag and more than 24 hours between start and completion. Full reviews are joined on `review_id`; an interaction
without one is kept. Reference sizes:

| Genre (`<genre>`) | Rows in `reviews_and_interactions_<genre>` | Rows in `books_<genre>` |
|---|---:|---:|
| `fantasy_paranormal` | 4,675,458 | 188,933 |
| `history_biography` | 2,570,545 | 209,324 |
| `mystery_thriller_crime` | 2,463,592 | 156,212 |

## Evaluation users

A user is eligible with at least 5 reviews of 500 or more characters (the profile) and at least 10 further rated items
(the held-out positives). A seeded draw of eligible users, 1% of all users, forms the test set, and another 1% the
validation set. All other users are the training pool of collaborative filtering.

| Dataset | Cap per split |
|---|---|
| Mystery, Thriller & Crime | none: 2,775 users on each side before subsampling |
| the other five | 1,000 (content filtering can reduce the number of scored users) |

The options of `paper/scripts/build_dataset.py` (`--test-frac`, `--n-test-users`, `--min-profile-reviews`, ...) set these
rules, and the job files hold the values of each dataset. `--n-eval-users` of `paper/scripts/run_eval.py` evaluates a
random subsample of a split.
