"""Schema for Goodreads database data.

Class names and attributes may not exactly match the original DB schema, but
are designed to be more user-friendly and Python-esque (this is not an ORM).

Data extracted from: https://mengtingwan.github.io/data/goodreads
"""
import json
import sqlite3
import logging
from typing import ClassVar
from datetime import datetime
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..generic_data import BaseInteraction, BaseItem


@dataclass(frozen=True, eq=True, kw_only=True)
class Interaction(BaseInteraction):
    """Review data schema.

    NOTE:
    - This class is compatible with data in `reviews_dedup` and `interactions_dedup` tables.
        - `reviews_dedup` contains textual reviews.
        - `interactions_dedup` contains both textual reviews and ratings.
    """

    user_id: str
    book_id: str
    review_id: str

    rating: int | None = None
    review_text: str | None = None
    n_votes: int | None = None
    n_comments: int | None = None

    date_added: datetime | None = None
    date_updated: datetime | None = None
    read_at: datetime | None = None
    started_at: datetime | None = None

    # ------------------------------------------------------------------
    # Required getters for BaseInteraction
    # ------------------------------------------------------------------
    def get_interaction_id(self) -> str:
        return self.review_id

    def get_user_id(self) -> str:
        return self.user_id

    def get_item_id(self) -> str:
        return self.book_id

    def get_date_updated(self) -> datetime | None:
        return self.date_updated

    def get_details(self) -> dict:
        return {
            "review_id": self.review_id,
            "book_id": self.book_id,
            "user_id": self.user_id,
            "rating": self.rating,
            "review_length": len(self.review_text) if self.review_text else None,
            "n_votes": self.n_votes,
            "n_comments": self.n_comments,
            "date_updated": self.date_updated,
        }

    def get_rating_value(self) -> float | None:
        return self.rating

    def get_review_text(self) -> str | None:
        return self.review_text

    @property
    def is_book_read(self) -> bool:
        return self.read_at is not None

    def describe(self, max_review_length: int = 10_000) -> str:
        """Generate a concise textual summary of the review.

        Parameters
        ----------
        max_review_length : int, optional
            Maximum number of characters for the review text. Default is 10,000.

        Returns
        -------
        str
            The review text, potentially truncated to fit within max_review_length.
        """
        if not self.review_text:
            logging.warning(f"Description requested for interaction {self.review_id} but no review text provided.")
            text = None
        else:
            text = self.review_text.strip().replace("\n", " ").replace("   ", " ")
            if max_review_length is None or len(text) > max_review_length:
                text = text[:max_review_length - 3].rstrip() + "..."

        def is_nan(x) -> bool:
            """Check if a value is NaN."""
            return x is None or x != x

        return (
            (f"Review: {text} | " if text else "")
            + (f"Likes: {int(self.n_votes)} | " if not is_nan(self.n_votes) else "")
            + (f"Comments: {int(self.n_comments)} | " if not is_nan(self.n_comments) else "")
            + (f"User rating: {int(self.rating)} (out of 5)" if not is_nan(self.rating) else "")
        )

    @classmethod
    def interaction_factory_sql(cls, cursor: sqlite3.Cursor, row: sqlite3.Row) -> "Interaction":
        """Interaction factory to use with `sqlite3.connect().row_factory = Interaction.interaction_factory_sql`."""
        # Convert row to dict by getting column names and values
        row_dict = {col[0]: row[idx] for idx, col in enumerate(cursor.description)}
        return cls.interaction_factory(row_dict)

    @classmethod
    def interaction_factory_pd(cls, row: pd.Series) -> "Interaction":
        """Interaction factory to use with pandas Rows retrieved from DB."""
        return cls.interaction_factory(row.to_dict())

    @classmethod
    def interaction_factory(cls, row_dict: dict) -> "Interaction":
        """Interaction factory to use with dicts."""

        # Parse date strings into datetime objects
        date_fields = ['date_added', 'date_updated', 'read_at', 'started_at']
        date_fields_dt = [f'{field}_dt' for field in date_fields]

        # Parse date strings into datetime objects
        for field_name, field_name_dt in zip(date_fields, date_fields_dt):
            if field_name in row_dict and row_dict[field_name]:
                row_dict[field_name] = datetime.strptime(row_dict[field_name], '%a %b %d %H:%M:%S %z %Y')
            elif field_name_dt in row_dict and row_dict[field_name_dt]:
                row_dict[field_name] = datetime.strptime(row_dict[field_name_dt], '%Y-%m-%d %H:%M:%S %z')
            else:
                row_dict[field_name] = None

        # Fetch relevant data
        interaction_obj_data = {
            key: obj
            for key, obj in row_dict.items()
            if key in Interaction.__annotations__.keys()
        }

        return cls(**interaction_obj_data)

    def delete_review_text(self) -> "Interaction":
        """Delete the review text from the interaction."""
        return replace(self, review_text=None)


@dataclass(frozen=True, eq=True)
class Author:
    """Author data schema."""

    author_id: str
    name: str

    average_rating: float = None
    ratings_count: int = None

    def describe(self, concise: bool = True):
        """Generate a description of the author suitable for LLM-based recommendations."""
        if concise:
            return f"{self.name}"
        else:
            return f"{self.name} (average author rating: {self.average_rating:.2f} from {self.ratings_count} ratings)"

    @classmethod
    def author_factory_sql(cls, cursor: sqlite3.Cursor, row: sqlite3.Row) -> "Author":
        """Author factory to use with `sqlite3.connect().row_factory = Author.author_factory_sql`."""
        # Convert row to dict by getting column names and values
        row_dict = {col[0]: row[idx] for idx, col in enumerate(cursor.description)}
        return cls.author_factory(row_dict)

    @classmethod
    def author_factory_pd(cls, row: pd.Series) -> "Author":
        """Author factory to use with pandas Rows retrieved from DB."""
        return cls.author_factory(row.to_dict())

    @classmethod
    def author_factory(cls, row_dict: dict) -> "Author":
        """Author factory to use with dicts."""
        author_obj_data = {k: v for k, v in row_dict.items() if k in cls.__annotations__}
        return cls(**author_obj_data)


@dataclass
class Book(BaseItem):
    """Book data schema."""

    book_id: str
    work_id: str

    title: str
    description: str

    average_rating: float
    ratings_count: int
    text_reviews_count: int

    language_code: str
    country_code: str
    num_pages: int
    publication_day: str
    publication_month: str
    publication_year: int

    # Dictionary of popular shelves and their counts
    popular_shelves: dict[str, int] = field(default_factory=dict)

    # List of Book IDs for similar books
    similar_books: list[str] = field(default_factory=list)

    # List of authors
    author_ids: list[str] = field(default_factory=list)

    isbn: str = None
    isbn13: str = None
    url: str = None
    image_url: str = None
    format: str = None
    series: str = None

    # **Fields from other tables**
    # Book identifier number used in interactions CSV file -- book_id_csv != book_id
    book_id_csv: int = None

    # List of genres (from user shelves)
    genres: list[str] = field(default_factory=list)

    # Extra information related to the book
    authors: list[Author] = field(default_factory=list)
    reviews: list[Interaction] = field(default_factory=list)

    # Percentage of book genre shelvings required to consider as book genre
    GENRE_SHELVES_CUTOFF_PCT: ClassVar[int] = 20

    def __hash__(self) -> int:
        return hash(self.book_id)

    def __eq__(self, other: "Book") -> bool:
        return self.book_id == other.book_id

    def get_item_id(self) -> str:
        """Unique identifier for the item (alias for book_id)."""
        return self.book_id

    def get_details(self) -> dict:
        """Get JSON-serializable details for this book."""
        return {
            "book_id": self.book_id,
            "title_len": len(self.title),
            "description_len": len(self.description) if self.description else None,
            "average_rating": self.average_rating,
            "ratings_count": self.ratings_count,
            "text_reviews_count": self.text_reviews_count,
            "language_code": self.language_code,
            "country_code": self.country_code,
            "num_pages": self.num_pages,
            "publication_day": self.publication_day,
            "publication_month": self.publication_month,
            "publication_year": self.publication_year,
        }

    def describe(   # noqa: C901
        self,
        *,
        cutoff_date: datetime = None,
        max_reviews: int = 0,
        show_rating: bool = False,
        concise: bool = False,
        filter_user_id: str = None,
    ) -> str:
        """Generate a description of the book suitable for LLM-based recommendations.

        Any data _after_ the cutoff date will not be used in the description.

        Parameters
        ----------
        cutoff_date : datetime
            The date to use as the cutoff for the reviews to include.
        max_reviews : int, optional
            Maximum number of reviews to include in the description.
        show_rating : bool, optional
            Whether to include the rating in the description.
        concise : bool, optional
            Whether to return a concise description (only a subset of fields).
        filter_user_id : str, optional
            If provided, reviews from this user will NOT be included in the
            description.

        Returns
        -------
        book_description : str
            A concise description string of the book with the following parts:
            - Title
            - Author(s)
            - Publication month and year
            - Page count
            - Average rating and number of ratings
            - Summary excerpt from the description
            - Top 2 genres
            - User review excerpts (if requested)
        """
        parts = []

        # Title
        parts.append(f"Title: {self.title}")

        # Authors
        if self.authors:
            authors_str = ", ".join(author.describe() for author in self.authors)
        else:
            logging.warning(f"No authors provided for book {self.book_id}")
            authors_str = "Unknown"
        parts.append(f"Author(s): {authors_str}")

        # Publication year
        if self.publication_year and not concise:
            if self.publication_month:
                try:
                    month_str = datetime.strptime(str(int(self.publication_month)), "%m").strftime("%B")
                    parts.append(f"Published: {month_str} {self.publication_year}")
                except (ValueError, TypeError):
                    parts.append(f"Published: {self.publication_year}")
            else:
                parts.append(f"Published: {self.publication_year}")

        # Number of pages
        if self.num_pages and not np.isnan(self.num_pages) and not concise:
            parts.append(f"Pages: {int(self.num_pages)}")

        # Rating information formatted to two decimal places
        if show_rating and self.average_rating is not None and self.ratings_count is not None and not concise:
            parts.append(f"Rating: {self.average_rating:.2f} (from {self.ratings_count} ratings)")

        # Genres: list up to two top genres
        if self.genres:
            parts.append(f"Genres: {', '.join(self.genres)}")

        # Description summary
        if self.description:
            if concise:
                concise_description = self.description.replace('\n', ' ').replace('   ', ' ').strip()
                parts.append(f"Summary: {concise_description}")
            else:
                parts.append(f"Summary:\n{self.description.strip()}")

        # Optionally, add review excerpts from provided Review objects
        if max_reviews > 0 and not self.reviews:
            logging.info(f"No reviews provided for book {self.book_id}")

        elif max_reviews > 0:
            # Get book reviews that are ok to show (before cutoff date, if provided)
            reviews_to_consider = [
                r for r in self.reviews
                if (
                    r.review_text
                    and r.get_date_updated()
                    and (cutoff_date is None or r.get_date_updated() < cutoff_date)
                    and (filter_user_id is None or r.get_user_id() != filter_user_id)
                )
            ]

            # Select reviews to include based on number of votes
            reviews_to_consider = sorted(reviews_to_consider, key=lambda x: x.n_votes, reverse=True)
            reviews_to_consider = reviews_to_consider[:max_reviews]

            if len(reviews_to_consider) < max_reviews:
                logging.info(
                    f"book_id={self.book_id} :: Only {len(reviews_to_consider)} "
                    f"/ {max_reviews} reviews found before cutoff date {cutoff_date}."
                )

            # Build reviews descriptions
            review_texts = [
                f"\t{i+1}. {r.describe()}."
                for i, r in enumerate(reviews_to_consider)
            ]
            reviews_str = "\n".join(review_texts)
            if len(reviews_to_consider) > 0:
                parts.append(f"Community User Reviews:\n{reviews_str}")
            else:
                parts.append("Community User Reviews: N/A (no reviews found).")

        if not concise:
            return "\n".join([f"- {p};" for p in parts])
        else:
            return " | ".join([p.replace("\n", " | ").replace("  ", " ") for p in parts])

    @classmethod
    def parse_genres_dict(cls, genres_dict: dict[str, int]) -> list[str]:
        """Parse genres from a dictionary to a sorted list of strings.

        Genres are sorted in descending order of shelves count, from most to
        least popular.

        Parameters
        ----------
        genres_dict : dict[str, int]
            Dictionary of genres and their counts (from user shelves).

        Returns
        -------
        list[str]
            List of genres where at least GENRE_SHELVES_CUTOFF_PCT% of the
            book's shelvings happen on that genre.
            List is SORTED in descending order of genre shelves count.
        """
        # Check empty input
        if not genres_dict:
            return []

        # Change "fantasy, paranormal" to "fantasy"
        if "fantasy, paranormal" in genres_dict:
            genres_dict["fantasy"] = genres_dict.pop("fantasy, paranormal")

        # Change "history, biography" to "history"
        # if "history, historical fiction, biography" in genres_dict:
        #     genres_dict["history"] = genres_dict.pop("history, historical fiction, biography")

        # Parse negative values in `genres_dict`
        # NOTE: For some reason, some shelves have negative counts...
        genres_dict = {k: v for k, v in genres_dict.items() if v > 0}

        # Eliminate fringe genres (low shelves count)
        total_shelves_count = sum(genres_dict.values())
        if total_shelves_count == 0:
            return []

        genres_dict = {
            genre: count
            for genre, count in genres_dict.items()
            if count / total_shelves_count >= cls.GENRE_SHELVES_CUTOFF_PCT / 100
        }

        return sorted(genres_dict.keys(), key=lambda x: genres_dict[x], reverse=True)

    @classmethod
    def book_factory_sql(cls, cursor: sqlite3.Cursor, row: sqlite3.Row) -> "Book":
        """Book factory to use with `sqlite3.connect().row_factory = Book.book_factory_sql`."""
        # Convert row to dict by getting column names and values
        row_dict = {col[0]: row[idx] for idx, col in enumerate(cursor.description)}
        return cls.book_factory(row_dict)

    @classmethod
    def book_factory_pd(cls, row: pd.Series) -> "Book":
        """Book factory to use with pandas Rows retrieved from DB."""
        return cls.book_factory(row.to_dict())

    @classmethod
    def book_factory(cls, row_dict: dict) -> "Book":
        """Book factory to use with dicts.

        Parameters
        ----------
        row_dict : dict
            Dictionary containing book data with JSON fields as strings

        Returns
        -------
        Book
            Book instance with parsed fields

        Notes
        -----
        Assumes some fields from other tables are available in the row:
        - `book_id_csv`, from table `book_id_map`
        - `genres`, from table `book_genres_initial`
        """
        # **Parse JSON fields**
        # List of Author IDs -- Table col. contains a list of dicts with author_id and role
        author_ids = json.loads(row_dict["authors_json"]) if row_dict["authors_json"] else []
        author_ids = [dct["author_id"] for dct in author_ids]
        row_dict.pop("authors_json")

        # Shelves -- Table col. contains a list of dicts with shelf_name and count
        popular_shelves = json.loads(row_dict["popular_shelves_json"]) if row_dict["popular_shelves_json"] else []
        popular_shelves = {dct["name"]: dct["count"] for dct in popular_shelves}

        # List of Book IDs for similar books
        similar_books = json.loads(row_dict["similar_books_json"]) if row_dict["similar_books_json"] else []

        # Parse genres if available (from fantasy_books or book_genres_initial table)
        genres = {}
        if 'genres_json' in row_dict and row_dict["genres_json"]:
            genres = cls.parse_genres_dict(json.loads(row_dict["genres_json"]))

        # Add fields to row_dict
        row_dict.update({
            "author_ids": author_ids,
            "popular_shelves": popular_shelves,
            "similar_books": similar_books,
            "genres": genres,
        })

        # Filter to only fields in Book class
        book_fields = {k: v for k, v in row_dict.items() if k in cls.__annotations__}

        return cls(**book_fields)

    def unlink_interactions_from_users(self, users: set[str] | list[str]) -> None:
        """Unlink interactions from users."""
        self.reviews = [
            review
            for review in self.reviews
            if review.get_user_id() not in users
        ]
