import logging
from datetime import datetime
from collections import defaultdict

import numpy as np

from .schema import Interaction, Book
from ..generic_data import BaseUser, UserType


class User(BaseUser):
    """A mutable User class to store user data.
    NOTE: There is no corresponding 'Users' table in the DB.
    """

    def __init__(
        self,
        interactions: list[Interaction],
        books: list[Book],
        *,
        text_profile: str = None,
        interactions_used_for_text_profile: list[str] = None,
        tags: list[str] = None,
        user_type: UserType = UserType.FULL,
    ):
        """Create a User profile instance from a user's interactions with books.

        Parameters
        ----------
        interactions : list[Interaction]
            List of the user's interactions with books.
        books : list[Book]
            List of books interacted with by the user (will only include books
            that the user has interacted with).
        text_profile : str, optional
            Text profile of the user.
        interactions_used_for_text_profile : list[str], optional
            List of review_ids that were used to generate the text profile.
        tags : list[str], optional
            Tags of the user.
        user_type : UserType, optional
            Type of user instance (FULL, PROFILE, or EVAL).
            Defaults to FULL.
        """

        # Minor checks on input params
        if len(interactions) == 0 or len(books) == 0:
            raise ValueError("Expected at least one interaction and one book, got 0.")

        # All interactions must be from the same user
        interactions_user_ids = {it.get_user_id() for it in interactions}
        if len(interactions_user_ids) != 1:
            raise ValueError(f"Expected 1 user_id, got {len(interactions_user_ids)}: {interactions_user_ids}.")
        user_id = interactions_user_ids.pop()

        # Maintain only books in interactions
        book_ids_interacted_with = {it.book_id for it in interactions}
        books_interacted_with = [b for b in books if b.book_id in book_ids_interacted_with]

        # Initialize User instance attributes
        self._user_id = user_id
        self._interactions_map = {it.review_id: it for it in interactions}
        self._books_map = {b.book_id: b for b in books_interacted_with}

        # Initialize text profile, tags, and user type in base class
        super().__init__(
            text_profile=text_profile,
            interactions_used_for_text_profile=interactions_used_for_text_profile,
            tags=tags,
            user_type=user_type,
        )

        # Populate helper attributes
        self._book_to_interaction_map = {}
        self._interaction_to_book_map = {}
        self._populate_helper_attributes()

        self._logger = logging.getLogger(__name__)

    @property
    def user_id(self):
        """For backwards compatibility with old code. Use get_user_id() instead."""
        return self.get_user_id()

    def split_into_user_profile_and_eval_data(self, min_review_length: int = 1) -> tuple["User", "User"]:
        """Split user into reviews for the user_profile and ratings for the user_eval.

        The user_profile has the profile interactions ("train"-like data), and
        the user_eval has the eval interactions ("test"-like data).

        Parameters
        ----------
        min_review_length : int, optional
            Minimum length of a review to be included in the user_profile.
            Defaults to 1.

        Returns
        -------
        user_profile, user_eval : tuple[User, User]
            A tuple containing two User objects:
            - `user_profile` has the profile interactions ("train"-like data);
            - `user_eval` has the eval interactions ("test"-like data).
        """

        # Get interactions with text reviews
        user_reviews_for_profile = [
            it for it in self.get_interactions_sorted()
            if (
                it.get_review_text() is not None
                and len(it.get_review_text()) >= min_review_length
            )
        ]

        # Get all _other_ interactions as ratings
        user_ratings_for_eval = [
            it for it in self.get_interactions_sorted()
            if it.review_id not in {up_it.review_id for up_it in user_reviews_for_profile}
        ]

        user_profile = User(
            interactions=user_reviews_for_profile,
            books=self.get_items(),
            text_profile=self.text_profile,
            interactions_used_for_text_profile=self.interactions_used_for_text_profile,
            tags=self.tags,
            user_type=UserType.PROFILE,
        )
        user_eval = User(
            interactions=user_ratings_for_eval,
            books=self.get_items(),
            text_profile=self.text_profile,
            interactions_used_for_text_profile=self.interactions_used_for_text_profile,
            tags=self.tags,
            user_type=UserType.EVAL,
        )
        return user_profile, user_eval

    # text_profile, interactions_used_for_text_profile, tags, and user_type are
    # inherited from BaseUser

    def set_text_profile(
        self,
        text_profile: str,
        *,
        interactions_used_for_text_profile: list[str],
        tags: list[str] = None,
    ):
        """Set the text profile of the user."""
        self._logger.debug(f"Setting text profile for user_id={self.user_id}.")
        if self.text_profile is not None and len(self.text_profile.strip()) > 0:
            self._logger.warning(
                f"Text profile for user_id={self.user_id} already set; "
                f"overwriting with new text profile.")
        super().set_text_profile(
            text_profile,
            interactions_used_for_text_profile=interactions_used_for_text_profile,
            tags=tags,
        )

    def _populate_helper_attributes(self):
        # Reset helper attributes
        self._book_to_interaction_map = {}
        self._interaction_to_book_map = {}

        # Validate consistency between interactions and books
        books_read = {rv.book_id for rv in self.get_interactions_sorted() if rv.is_book_read}
        all_books = {b.book_id for b in self.get_items()}
        if books_read - all_books:
            raise ValueError(
                f"Expected all books read to be provided in the list of books. "
                f"Missing books: {books_read - all_books}.")

        # Populate book_to_interaction_map and interaction_to_book_map
        for rv in self.get_interactions_sorted():
            assert rv.get_user_id() == self.user_id
            self._book_to_interaction_map[rv.book_id] = rv.review_id
            self._interaction_to_book_map[rv.review_id] = rv.book_id

    def get_user_id(self) -> str:
        """User ID."""
        return self._user_id

    def get_interactions_sorted(self) -> list[Interaction]:
        """Interactions SORTED chronologically (from oldest to newest)."""
        return sorted(
            self._interactions_map.values(),
            key=lambda x: x.get_date_updated() if x.get_date_updated() is not None else datetime.min
        )

    def get_items(self) -> list[Book]:
        """Items interacted with by the user (alias for books)."""
        return list(self._books_map.values())

    @property
    def books_read(self) -> list[Book]:
        """Books read by the user, sorted chronologically."""
        return [
            self.interaction_to_book(interaction.review_id)
            for interaction in self.get_interactions_sorted()
            if interaction.is_book_read
        ]

    @property
    def books_rated(self) -> list[Book]:
        """Books rated by the user, sorted chronologically."""
        return [
            self.interaction_to_book(interaction.review_id)
            for interaction in self.get_interactions_sorted()
            if interaction.is_item_rated
        ]

    def book_to_interaction(self, book_id: str) -> Interaction:
        """Get the Interaction instance for a given book_id."""
        review_id = self._book_to_interaction_map.get(book_id)
        if review_id is None:
            raise ValueError(f"No review found for book_id={book_id} from user_id={self.user_id}.")
        return self._interactions_map[review_id]

    def interaction_to_book(self, review_id: str) -> Book:
        """Get the Book instance for a given review_id."""
        # Validate input params
        if review_id not in self._interactions_map:
            raise ValueError(f"Review review_id={review_id} not found in user_id={self.user_id} interactions.")

        book_id = self._interaction_to_book_map.get(review_id)
        if book_id is None:
            raise ValueError(f"Book book_id={book_id} not found in user_id={self.user_id} books.")
        return self._books_map[book_id]

    def split_interactions_on_date(self, cutoff_date: datetime) -> tuple[list[Interaction], list[Interaction]]:
        """Split interactions into before and after `cutoff_date` based on `date_updated`.

        Parameters
        ----------
        cutoff_date : datetime
            The date to split the interactions on. Interactions with
            `date_updated` BEFORE this date will be in the first group, and
            interactions with `date_updated` EQUAL TO OR AFTER this date will
            be in the second group.

        Returns
        -------
        past_interactions, future_interactions : tuple[list[Interaction], list[Interaction]]
            A tuple containing two lists of interactions: First the past
            interactions, and second the present and future interactions.
        """
        # Get index of the first interaction after the cutoff date
        cutoff_idx = next(
            (
                i
                for i, interaction in enumerate(self.get_interactions_sorted())
                if interaction.get_date_updated()
                and interaction.get_date_updated() >= cutoff_date
            ),
            len(self.get_interactions_sorted()),
        )

        # Split interactions
        past_interactions, future_interactions = (
            self.get_interactions_sorted()[:cutoff_idx],
            self.get_interactions_sorted()[cutoff_idx:]
        )

        # Sanity check
        assert all(i.get_date_updated() and i.get_date_updated() < cutoff_date for i in past_interactions)
        assert all(i.get_date_updated() and i.get_date_updated() >= cutoff_date for i in future_interactions)

        return past_interactions, future_interactions

    def compute_average_rating_given_interactions(self, interactions: list[Interaction]) -> float:
        """Get the average rating given by this User given a list of interactions."""
        return float(np.mean([
            review.get_rating_value()
            for review in interactions
            if (
                review.is_item_rated
                and review.get_rating_value() is not None
                and review.get_rating_value() > 0
            )
        ]))

    def compute_genre_stats_given_interactions(self, interactions: list[Interaction]) -> list[dict]:
        """Get the genre statistics of this User's past interactions.

        Calculates statistics about the user's interactions with different book genres,
        including the number of interactions, average rating, and average difference
        between the user's ratings and the books' average ratings.

        Parameters
        ----------
        interactions : list[Interaction]
            List of interactions to consider.

        Returns
        -------
        list[dict]
            List of dictionaries containing genre statistics, sorted by number of interactions
            in descending order. Each dictionary contains:
            - 'genre': Name of the genre
            - 'n_interactions': Number of books in this genre the user has rated
            - 'avg_rating': Average rating given by the user to books in this genre
            - 'avg_diff': Average difference between user's rating and book's average rating

        Notes
        -----
        Only considers interactions where the user has read the book and
        provided a rating.
        """
        genre_stats = defaultdict(list)

        # Collect stats
        for review in interactions:
            # Get review's book
            book = self.interaction_to_book(review.review_id)

            # Update genre stats
            for genre in book.genres:
                genre_stats[genre].append({
                    "rating": review.get_rating_value(),
                    "diff": review.get_rating_value() - book.average_rating
                })

        # Compute aggregate stats
        agg_genre_stats = [
            {
                "genre": genre,
                "n_interactions": len(stats),
                "avg_rating": np.mean([s["rating"] for s in stats]),
                "avg_diff": np.mean([s["diff"] for s in stats]),
            }
            for genre, stats in genre_stats.items()
        ]

        # Sort genres by number of interactions
        return sorted(agg_genre_stats, key=lambda x: x["n_interactions"], reverse=True)

    def compute_author_stats_given_interactions(self, interactions: list[Interaction]) -> list[dict]:
        """Get the author stats of this User's past interactions.

        Parameters
        ----------
        interactions : list[Interaction]
            List of interactions to consider.

        Returns
        -------
        list[dict]
            List of dictionaries containing author statistics, sorted by number of interactions.
            Each dictionary contains:
            - 'author_name': Name of the author
            - 'n_interactions': Number of books by this author the user has read
            - 'avg_rating': Average rating given by the user to this author's books
            - 'avg_diff': Average difference between user's rating and book's average rating
        """
        author_stats = defaultdict(list)

        # Collect stats
        for review in interactions:
            # Get review's book
            book = self.interaction_to_book(review.review_id)

            # Update author stats for each author of the book
            for author in book.authors:
                author_stats[author.name].append({
                    "rating": review.get_rating_value(),
                    "diff": review.get_rating_value() - book.average_rating
                })

        # Compute aggregate stats
        agg_author_stats = [
            {
                "author_name": author_name,
                "n_interactions": len(stats),
                "avg_rating": np.mean([s["rating"] for s in stats]),
                "avg_diff": np.mean([s["diff"] for s in stats]),
            }
            for author_name, stats in author_stats.items()
        ]

        # Sort authors by number of interactions
        return sorted(agg_author_stats, key=lambda x: x["n_interactions"], reverse=True)

    def get_interaction_ids_before_cutoff_date(
        self,
        cutoff_date: datetime,
    ) -> list[str]:
        """Get the interaction IDs before a given cutoff date."""
        return [
            r.review_id
            for r in self.get_interactions_sorted()
            if r.get_date_updated() and r.get_date_updated() < cutoff_date
        ]

    def describe(
        self,
        *,
        interaction_ids_to_include: list[str] = None,
        cutoff_date: datetime = None,
        include_user_stats: bool = True,
        max_reviews: int = None,
        top_n: int = 3,
    ) -> str:
        """Generate a description of the user's reading preferences (user profile).

        Parameters
        ----------
        interaction_ids_to_include : list[str], optional
            List of interaction IDs to include in the description.
        cutoff_date : datetime
            No interactions **after** this date will be included in the description.
        include_user_stats : bool, optional
            Whether to include user statistics in the description.
        max_reviews : int, optional
            Maximum number of reviews to include in the description, starting with
            the most recent reviews. If None (default), include all reviews.
        top_n : int, optional
            Number of top genres, authors, and example user interactions to include
            in the description, by default 3.

        Returns
        -------
        user_profile_str : str
            A string containing user statistics, favorite genres, authors, and
            example past interactions.
        """
        # Get interactions IDs to include given the cutoff date
        if cutoff_date is not None:
            assert interaction_ids_to_include is None, \
                "Cannot specify both `interaction_ids_to_include` and `cutoff_date`."
            interaction_ids_to_include = self.get_interaction_ids_before_cutoff_date(cutoff_date)

        # Get interactions to consider given their IDs
        if interaction_ids_to_include is not None:
            interactions_to_consider = [
                self._interactions_map[id]
                for id in interaction_ids_to_include
            ]
        else:
            interactions_to_consider = self.get_interactions_sorted()

        # Log info message when using only a subset of interactions for user description
        if len(interactions_to_consider) < len(self.get_interactions_sorted()):
            self._logger.info(
                f"Using only a subset of interactions for user description "
                f"(user_id={self.get_user_id()}, "
                f"n_interactions={len(interactions_to_consider)}/{len(self.get_interactions_sorted())})."
            )

        # Sort interactions from oldest to most recent
        interactions_to_consider = sorted(
            interactions_to_consider,
            key=lambda x: x.get_date_updated() if x.get_date_updated() is not None else datetime.min,
            reverse=False,
        )

        # Check if there are any interactions to consider
        if not interactions_to_consider:
            self._logger.error(
                f"Called describe() on a user with empty `interactions_to_consider` "
                f"(cutoff_date={cutoff_date}, user_id={self.user_id})."
            )
            return "**Brand new user with no interactions.**"

        # Start constructing user info string
        avg_rating = self.compute_average_rating_given_interactions(interactions_to_consider)
        user_info_str = f"""\
User has read {len(interactions_to_consider)} {'books' if len(interactions_to_consider) > 1 else 'book'} \
and gave an average rating of {avg_rating:.1f} (out of 5).
"""

        if include_user_stats:
            sorted_genres_stats = self.compute_genre_stats_given_interactions(interactions_to_consider)
            sorted_authors_stats = self.compute_author_stats_given_interactions(interactions_to_consider)

            # Aggregate genre stats
            genre_stats_str = "\n".join([
                f"- {stats['genre'].capitalize()}: User read {stats['n_interactions']} book(s), "
                f"and gave an average star rating of {stats['avg_rating']:.1f}."
                # f"with an average difference of {stats['avg_diff']:.1f} "
                # f"from the book average rating."
                for stats in sorted_genres_stats[:top_n]
            ])

            # Aggregate author stats
            author_stats_str = "\n".join([
                f"- {stats['author_name']}: User read {stats['n_interactions']} book(s), "
                f"and gave an average star rating of {stats['avg_rating']:.1f}."
                # f"with an average difference of {stats['avg_diff']:.1f} "
                # f"from the book average rating."
                for stats in sorted_authors_stats[:top_n]
            ])

            most_read_genres = [stats['genre'] for stats in sorted_genres_stats[:top_n]]
            most_read_authors = [stats['author_name'] for stats in sorted_authors_stats[:top_n]]

            # Format all user information
            # - Number of books read
            # - Average rating
            # - Favorite genres + genre stats description
            # - Favorite authors + author stats description
            user_info_str = f"""\
{user_info_str}
Their most read {'genres are' if len(most_read_genres) > 1 else 'genre is'} {', '.join(most_read_genres)}:
{genre_stats_str}

Their most read {'authors are' if len(most_read_authors) > 1 else 'author is'} {', '.join(most_read_authors)}:
{author_stats_str}
"""

        # If max_reviews is not None, truncate the list
        if max_reviews is not None:
            interactions_to_consider = interactions_to_consider[:max_reviews]

        # Format past reviews / interactions
        user_past_interactions_str = (
            "User's past books read and reviewed (from oldest to most recent read):\n"
            + "\n".join([
                (
                    f"- {self.interaction_to_book(review.review_id).describe(concise=True, max_reviews=0)}"
                    f" | User's {review.describe()}."
                )
                for review in interactions_to_consider
            ])
        )
        return user_info_str + "\n" + user_past_interactions_str
