"""Goodreads DB that conforms to the generic BaseDB interface.

Database data was downloaded from:
https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html

Some files initially had a `.json` extension but had `.jsonl` contents (a json
object per line of the file), so they were renamed to `.jsonl`.
"""
import logging
import sqlite3
from pathlib import Path
from typing import Callable
from collections import defaultdict

import pandas as pd
from tqdm.auto import tqdm

from ..generic_data.db import BaseDB
from .schema import Interaction, Book, Author
from .user import User

DATA_DIR = Path("~/data").expanduser() / "goodreads"
DB_PATH = DATA_DIR / "goodreads.db"


def _read_sql_query(query: str, conn: sqlite3.Connection) -> pd.DataFrame:
    """``pd.read_sql_query`` with TEXT columns as on pandas < 3: object dtype, SQL NULL -> ``None``.

    pandas >= 3 reads text columns with its ``str`` dtype, which stores SQL NULL as NaN (a float).
    The Goodreads objects expect ``None`` there: e.g. ``Interaction.review_text`` (NULL in ~70% of
    the rows of the ``reviews_and_interactions_*`` tables), ``Book.isbn``, ``Book.publication_year``.
    On pandas < 3 no column has the ``str`` dtype, so this is a no-op there.
    """
    df = pd.read_sql_query(query, conn)
    for i, dtype in enumerate(df.dtypes):
        if isinstance(dtype, pd.StringDtype):
            col = df.iloc[:, i].astype(object)
            df.isetitem(i, col.where(col.notna(), None))
    return df


class GoodreadsDB(BaseDB[User, Book, Interaction]):
    def __init__(
        self,
        db_path: str | Path = DB_PATH,
        *,
        interactions_table: str,
        books_table: str,
        authors_table: str,
        users_table: str = None,
    ):
        """
        Initialize GoodreadsDB with a database path and table names.

        Parameters
        ----------
        db_path : str | Path
            Path to the SQLite database file.
        interactions_table : str
            Name of the interactions table.
        books_table : str
            Name of the books table.
        authors_table : str
            Name of the authors table.
        users_table : str, optional
            Name of the users table, if present.
        """
        # Initialize instance attributes
        super().__init__()
        self._db_path = Path(db_path)
        self._users_table = users_table
        self._interactions_table = interactions_table
        self._books_table = books_table
        self._authors_table = authors_table

        # Attributes for fetched DataFrames
        self._interactions_df = None
        self._books_df = None
        self._authors_df = None

        # Goodreads-specific aggregated objects not covered by BaseDB
        self._authors_map = None

        # Setup instance logger
        self._logger = logging.getLogger(f"{self.__class__.__name__}")

        self._logger.info("Initialized GoodreadsDB with db_path: %s", self._db_path)

    def _get_db_uri(self) -> str:
        """Get the URI for the database with appropriate flags."""
        return f"file:{self._db_path}?immutable=1&nolock=1"

    @property
    def authors(self) -> list[Author]:
        """Authors loaded for the current dataset."""
        self._ensure_initialized("authors property")
        assert self._authors_map is not None
        return list(self._authors_map.values())

    @property
    def authors_map(self) -> dict[str, Author]:
        """Mapping from author_id to `Author`."""
        self._ensure_initialized("authors_map property")
        assert self._authors_map is not None
        return self._authors_map

    def interaction_to_book(self, review_id: str | Interaction) -> Book:
        """Get the Book instance for a given interaction or review_id."""
        self._ensure_initialized("interaction_to_book")
        assert self._interactions_map is not None and self._items_map is not None
        if isinstance(review_id, Interaction):
            review_id = review_id.review_id
        return self._items_map[self._interactions_map[review_id].book_id]

    def run_query(
        self,
        sql_query: str,
        row_factory: Callable = None,
    ) -> list:
        """
        Run a query on the database and return results.

        Parameters
        ----------
        sql_query : str
            SQL query to execute.
        row_factory : Callable, optional
            Factory function to create row objects, by default None.

        Returns
        -------
        list
            Query results.
        """
        self._logger.info("Running query: %s", sql_query)
        with sqlite3.connect(self._get_db_uri(), uri=True) as conn:
            conn.row_factory = row_factory if row_factory else sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(sql_query)
            data = cursor.fetchall()
        self._logger.info("Query returned %d rows", len(data))
        return data

    # -----------------
    # BaseDB hook impls
    # -----------------
    def load_interactions(self, **loader_kwargs) -> dict[str, Interaction]:
        """Load domain interactions.

        Returns
        -------
        dict[str, Interaction]
            Mapping from review_id to `Interaction`.
        """
        users_table = loader_kwargs.get("users_table", self._users_table)
        books_table = loader_kwargs.get("books_table", self._books_table)
        self._fetch_interactions_df(self._interactions_table, users_table=users_table, books_table=books_table)
        return self._create_interaction_objects()

    def load_items(self, **loader_kwargs) -> dict[str, Book]:
        """Load domain items (books).

        Returns
        -------
        dict[str, Book]
            Mapping from book_id to `Book`.
        """
        interactions_table = loader_kwargs.get("interactions_table", self._interactions_table)
        users_table = loader_kwargs.get("users_table", self._users_table)
        books_table = loader_kwargs.get("books_table", self._books_table)
        authors_table = loader_kwargs.get("authors_table", self._authors_table)

        # Fetch books and authors frames
        self._fetch_books_df(books_table, interactions_table=interactions_table, users_table=users_table)
        self._fetch_authors_df(authors_table)

        # Create maps
        books_map = self._create_book_objects()
        self._authors_map = self._create_author_objects(books_map)
        return books_map

    def load_users(
        self,
        *,
        interactions: dict[str, Interaction],
        items: dict[str, Book],
        **loader_kwargs,
    ) -> dict[str, User]:
        """Construct user objects for the domain.

        Parameters
        ----------
        interactions : dict[str, Interaction]
            Already loaded interactions.
        items : dict[str, Book]
            Already loaded items.

        Returns
        -------
        dict[str, User]
            Mapping from user_id to `User`.
        """
        # Reuse the fetched dataframe to group by user and create User objects
        return self._create_user_objects(interactions, items)

    def populate_relationships(
        self,
        *,
        users: dict[str, User],
        items: dict[str, Book],
        interactions: dict[str, Interaction],
        **loader_kwargs,
    ) -> None:
        """Establish cross-object references among books, reviews, and authors.

        This links `Book.reviews` and `Book.authors` using the already created
        maps stored on this instance.
        """
        if self._authors_map is None:
            # Ensure authors exist even if load_items wasn't called first explicitly
            self._authors_map = self._create_author_objects(items)
        self._link_books_with_reviews(items, interactions)
        self._link_books_with_authors(items, self._authors_map)

    def _fetch_interactions_df(
        self,
        interactions_table: str = None,
        *,
        users_table: str = None,
        books_table: str = None,
    ) -> pd.DataFrame:
        """
        Fetch interactions data from the database and store it as an attribute.

        Parameters
        ----------
        interactions_table : str, optional
            Name of the interactions table. If not provided, the instance default is used.
        users_table : str, optional
            Name of the users table for filtering (join performed if provided).
        books_table : str, optional
            Name of the books table for filtering (join performed if provided).

        Returns
        -------
        pd.DataFrame
            DataFrame containing interactions data.
        """
        table = interactions_table if interactions_table is not None else self._interactions_table
        self._logger.info("Fetching interactions data from table: %s", table)
        query = f"SELECT i.* FROM {table} i"
        if users_table:
            query += f"\nJOIN {users_table} u ON i.user_id = u.user_id"
        if books_table:
            query += f"\nJOIN {books_table} b ON i.book_id = b.book_id"
        query += "\nORDER BY i.user_id, i.book_id"

        with sqlite3.connect(self._get_db_uri(), uri=True) as conn:
            self._interactions_df = _read_sql_query(query, conn)

        self._logger.info("Fetched %d interaction records", len(self._interactions_df))
        return self._interactions_df

    def _fetch_books_df(
        self,
        books_table: str = None,
        *,
        interactions_table: str = None,
        users_table: str = None,
        genres_table: str = "book_genres_initial",
    ) -> pd.DataFrame:
        """
        Fetch books data from the database and store it as an attribute.

        Parameters
        ----------
        books_table : str, optional
            Name of the books table. If not provided, the instance default is used.
        interactions_table : str, optional
            Name of the interactions table for filtering (join performed if provided).
        users_table : str, optional
            Name of the users table for filtering. Must provide an interactions_table if provided.
        genres_table : str, optional
            Name of the genres table for filtering (join performed if provided).

        Returns
        -------
        pd.DataFrame
            DataFrame containing books data.

        Raises
        ------
        ValueError
            If users_table is provided without an interactions_table.
        """
        table_books = books_table if books_table is not None else self._books_table
        self._logger.info("Fetching books data from table: %s", table_books)
        query = f"SELECT DISTINCT b.* FROM {table_books} b"
        if interactions_table:
            query += f"\nJOIN {interactions_table} i ON b.book_id = i.book_id"
            if users_table:
                query += f"\nJOIN {users_table} u ON i.user_id = u.user_id"
        if users_table and not interactions_table:
            raise ValueError("Must provide an `interactions_table` if providing a `users_table`.")

        if genres_table:
            query = query.replace("SELECT DISTINCT b.* FROM", "SELECT DISTINCT b.*, g.genres_json FROM")
            query += f"\nJOIN {genres_table} g ON b.book_id = g.book_id"

        query += "\nORDER BY b.book_id"

        with sqlite3.connect(self._get_db_uri(), uri=True) as conn:
            self._books_df = _read_sql_query(query, conn)

        self._logger.info("Fetched %d book records", len(self._books_df))
        return self._books_df

    def _fetch_authors_df(
        self,
        authors_table: str = None,
    ) -> pd.DataFrame:
        """
        Fetch authors data from the database and store it as an attribute.

        Parameters
        ----------
        authors_table : str, optional
            Name of the authors table. If not provided, the instance default is used.

        Returns
        -------
        pd.DataFrame
            DataFrame containing authors data.
        """
        table_authors = authors_table if authors_table is not None else self._authors_table
        self._logger.info("Fetching authors data from table: %s", table_authors)
        query = f"SELECT * FROM {table_authors} ORDER BY author_id;"
        with sqlite3.connect(self._get_db_uri(), uri=True) as conn:
            self._authors_df = _read_sql_query(query, conn)
        self._logger.info("Fetched %d author records", len(self._authors_df))
        return self._authors_df

    def _fetch_data_from_db(
        self,
        *,
        users_table: str = None,
        interactions_table: str = None,
        books_table: str = None,
        authors_table: str = None,
    ):
        """
        Call all underlying fetch_* methods to load data from the database.
        The fetched data is stored as attributes on the instance.

        Parameters
        ----------
        users_table : str, optional
            Name of the users table.
        interactions_table : str, optional
            Name of the interactions table.
        books_table : str, optional
            Name of the books table.
        authors_table : str, optional
            Name of the authors table.
        """
        self._fetch_interactions_df(interactions_table, users_table=users_table, books_table=books_table)
        self._fetch_books_df(books_table, interactions_table=interactions_table, users_table=users_table)
        self._fetch_authors_df(authors_table)
        self._logger.info("Completed fetching all data")

    def _create_data_objects(self):
        """Build the user, book and interaction objects from the fetched tables."""
        if any(df is None for df in [self._interactions_df, self._books_df, self._authors_df]):
            raise ValueError("Required data not fetched. Please call fetch_data_from_db() first.")
        self._logger.info("Starting aggregation of users data")
        interactions_map = self._create_interaction_objects()
        books_map = self._create_book_objects()
        self._authors_map = self._create_author_objects(books_map)
        self._link_books_with_reviews(books_map, interactions_map)
        self._link_books_with_authors(books_map, self._authors_map)
        users_map = self._create_user_objects(interactions_map, books_map)
        # Populate BaseDB internal maps for compatibility
        self._interactions_map = interactions_map
        self._items_map = books_map
        self._users_map = users_map
        self._logger.info("Aggregation complete. Created %d users", len(users_map))

    def _create_interaction_objects(self) -> dict[str, Interaction]:
        """Create Review objects and index them by review_id.

        Returns
        -------
        dict[str, Review]
            Mapping of review_id to Review instances.
        """
        # Requires self.interactions_df
        if self._interactions_df is None:
            raise ValueError("interactions_df not set. Please call fetch_interactions_df() first.")

        self._logger.info("Creating Interaction objects")
        interactions_map = {
            row["review_id"]: Interaction.interaction_factory_pd(row)
            for _, row in tqdm(
                self._interactions_df.iterrows(),
                total=len(self._interactions_df),
                desc="Creating Review objects",
            )
        }

        self._logger.info("Created %d Review objects", len(interactions_map))
        return interactions_map

    def _create_book_objects(self) -> dict[str, Book]:
        """Create Book objects and index them by book_id.

        Returns
        -------
        dict[str, Book]
            Mapping of book_id to Book instances.
        """
        # Requires self.books_df
        if self._books_df is None:
            raise ValueError("books_df not set. Please call fetch_books_df() first.")

        self._logger.info("Creating Book objects")
        books_map = {
            row["book_id"]: Book.book_factory_pd(row)
            for _, row in tqdm(
                self._books_df.iterrows(),
                total=len(self._books_df),
                desc="Creating Book objects",
            )
        }

        self._logger.info("Created %d Book objects", len(books_map))
        return books_map

    def _create_author_objects(self, books_map: dict) -> dict[str, Author]:
        """Create Author objects and index them by author_id.

        Filters authors_df to include only authors associated with books in books_map.

        Parameters
        ----------
        books_map : dict
            Mapping of book_id to Book instances.

        Returns
        -------
        dict[str, Author]
            Mapping of author_id to Author instances.
        """
        # Requires self.authors_df
        if self._authors_df is None:
            raise ValueError("authors_df not set. Please call fetch_authors_df() first.")

        valid_author_ids = {aid for book in books_map.values() for aid in book.author_ids}
        self._logger.info("Filtering authors for %d valid author IDs", len(valid_author_ids))
        filtered_authors_df = self._authors_df[
            self._authors_df["author_id"].isin(valid_author_ids)
        ]
        authors_map = {
            row["author_id"]: Author.author_factory_pd(row)
            for _, row in tqdm(
                filtered_authors_df.iterrows(),
                total=len(filtered_authors_df),
                desc="Creating Author objects",
            )
        }

        self._logger.info("Created %d Author objects", len(authors_map))
        return authors_map

    def _link_books_with_reviews(
        self,
        books_map: dict[str, Book],
        interactions_map: dict[str, Interaction],
    ) -> None:
        """Link/populate Book.reviews with Interaction instances.

        Will link only interactions with a review text.

        Parameters
        ----------
        books_map : dict
            Mapping of book_id to Book instances.
        interactions_map : dict
            Mapping of review_id to Review instances.
        """
        self._logger.info("Linking Book objects with their Review objects")

        # Construct map of book_id to review_ids
        book_id_to_review_ids = defaultdict(list)
        for curr_review_id, interaction in interactions_map.items():
            if interaction.review_text is not None and len(interaction.review_text.strip()) > 10:
                book_id_to_review_ids[interaction.book_id].append(curr_review_id)

        # Link reviews to books
        total_reviews_linked = 0
        for bk_id, bk in books_map.items():
            review_ids = book_id_to_review_ids.get(bk_id, [])
            bk.reviews = [interactions_map[rid] for rid in review_ids]
            total_reviews_linked += len(bk.reviews)

        self._logger.info(
            f"Linked {total_reviews_linked} reviews to {len(books_map)} books; "
            f"left out {len(interactions_map) - total_reviews_linked} "
            f"interactions with no review text.",
        )

    def _link_books_with_authors(self, books_map: dict, authors_map: dict) -> None:
        """Update each Book object in books_map with the corresponding Author objects.

        Parameters
        ----------
        books_map : dict
            Mapping of book_id to Book instances.
        authors_map : dict
            Mapping of author_id to Author instances.
        """
        self._logger.info("Linking Book objects with their Author objects")
        for book in books_map.values():
            # Only include authors that are present in the authors_map
            book.authors = [authors_map[aid] for aid in book.author_ids if aid in authors_map]
        self._logger.info("Linked authors to %d Book objects", len(books_map))

    def _create_user_objects(
        self,
        interactions_map: dict,
        books_map: dict,
    ) -> dict[str, User]:
        """Create User objects from interactions_df using the provided mappings.

        Parameters
        ----------
        interactions_map : dict
            Mapping of all review_id to Interaction instances.
        books_map : dict
            Mapping of all book_id to Book instances.

        Returns
        -------
        dict[str, User]
            Mapping of user_id to User instances.
        """
        self._logger.info("Creating User objects from interaction data")
        users_map = {}
        unique_users = self._interactions_df["user_id"].unique()
        for user_id, group in tqdm(
            self._interactions_df.groupby("user_id"),
            total=len(unique_users),
            desc="Creating User objects",
        ):
            user_interactions = [interactions_map[rv_id] for rv_id in group["review_id"]]
            user_books = [books_map[bk_id] for bk_id in group["book_id"]]
            users_map[user_id] = User(user_interactions, user_books)
        self._logger.info("Created %d User objects", len(users_map))
        return users_map
