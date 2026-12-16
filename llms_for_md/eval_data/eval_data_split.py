"""Generate evaluation data points for recommendation datasets."""
import abc
import itertools
import math
import logging
import numpy as np
from typing import Iterator, ClassVar, Any, Literal, Generic, TypeVar, Sequence

from .base import LLMEvalPoint
from .interaction_eval_point import UserInteractionsEvalPoint
from ..utils import hash_dict
from ..generic_data import BaseDB, BaseUser, BaseItem, BaseInteraction, UserType

UserT = TypeVar("UserT", bound=BaseUser)
ItemT = TypeVar("ItemT", bound=BaseItem)
InteractionT = TypeVar("InteractionT", bound=BaseInteraction)


class EvalDataSplit(Generic[UserT, ItemT, InteractionT], abc.ABC):
    """Base class for evaluation data splitters.

    This class handles the train/test split of users according to criteria for
    test users (number of reviews, ratings, etc.).
    """

    DEFAULT_PROMPTING_PARAMS: ClassVar[dict[str, Any]] = {
        "item_max_reviews": 3,
        "item_show_rating": False,
        "user_max_reviews": None,   # Show all reviews in user's profile
    }
    PROMPTING_PARAM_ALIASES: ClassVar[dict[str, str]] = {
        "book_max_reviews": "item_max_reviews",
        "book_show_rating": "item_show_rating",
    }

    def __init__(
        self,
        *,
        db: BaseDB[UserT, ItemT, InteractionT],
        test_frac: float = 0.01,
        validation_frac: float = 0.01,
        n_test_users: int | None = None,
        n_validation_users: int | None = None,
        n_train_users: int | None = None,
        n_train_interactions: int | None = None,
        min_profile_reviews: int = 10,
        min_profile_review_len: int = 500,
        min_eval_nonreview_ratings: int = 0,
        prompting_params: dict[str, Any] | None = None,
        seed: int = 42,
    ):
        """Helper class to generate evaluation data points for a dataset.

        Handles the train/test split of users according to criteria for users
        in the evaluation (e.g., number of text reviews, review length, etc.),
        and generates evaluation data points from the test set users.

        Parameters
        ----------
        db : BaseDB
            The dataset database.
        test_frac : float, optional
            The fraction of users to include in the test set.
        validation_frac : float, optional
            The fraction of users to include in the validation set.
        n_test_users : int or None, optional
            Maximum number of test users. When set, the actual number of test
            users is ``min(int(n_total * test_frac), n_test_users)``. When
            ``None`` (default), only ``test_frac`` determines the count.
        n_validation_users : int or None, optional
            Maximum number of validation users. When set, the actual number of
            validation users is ``min(int(n_total * validation_frac),
            n_validation_users)``. When ``None`` (default), only
            ``validation_frac`` determines the count.
        n_train_users : int or None, optional
            Hard cap on the number of training users retained after the
            train/val/test split. When set, the train set is subsampled
            uniformly at random (without replacement) down to this size using
            the seeded RNG; if ``n_train_users`` is greater than or equal to
            the available train pool, all train users are kept and a warning
            is logged. When ``None`` (default), all train users are used.
            Subsampling does not affect the split hash, so eval-point
            artifacts generated with the full train set remain reusable.
            Mutually exclusive with ``n_train_interactions``.
        n_train_interactions : int or None, optional
            Target number of training interactions. When set, train users
            are shuffled with the seeded RNG and accumulated in shuffle
            order; sampling stops on the first user whose inclusion brings
            the cumulative interaction count to ``>= n_train_interactions``
            (so the actual count is always at least the target, with a
            small overshoot bounded by the last user's interactions). If
            the full pool's interaction sum is below the target, all train
            users are kept and a warning is logged. The actual achieved
            counts are exposed via :attr:`details` as
            ``n_train_interactions_actual`` and ``n_train_users_actual``.
            Like ``n_train_users``, this does not affect the split hash
            (eval-point artifacts remain reusable). Mutually exclusive
            with ``n_train_users``.
        min_profile_reviews : int, optional
            The minimum number of text reviews a user must have to be included
            in the test set. These reviews will be used to generate the user's
            text profile.
        min_profile_review_len : int, optional
            The minimum number of characters a review must have to be used for
            generating the user's text profile. Related to `min_profile_reviews`.
        min_eval_nonreview_ratings : int, optional
            The minimum number of (numeric) ratings a user must have to be
            included in the test set. These ratings will be used to evaluate the
            predictability of user's preferences; i.e., used as the evaluation
            set of interactions to measure performance metrics.
            To fulfill this constraint, some text reviews may be discarded (!)
            to make up the difference.
        prompting_params : dict[str, Any], optional
            Additional prompting parameters.
        seed : int, optional
            The seed for the random number generator.
        """
        self._db = db
        self._test_frac = test_frac
        self._validation_frac = validation_frac
        self._n_test_users = n_test_users
        self._n_validation_users = n_validation_users
        self._n_train_users = n_train_users
        self._n_train_interactions = n_train_interactions
        if n_train_users is not None and n_train_interactions is not None:
            raise ValueError(
                "n_train_users and n_train_interactions are mutually exclusive; "
                "set at most one of them."
            )
        # Populated by initialize_users_split() when n_train_interactions is set.
        self._n_train_interactions_actual: int | None = None
        self._n_train_users_actual: int | None = None
        self._min_profile_reviews = min_profile_reviews
        self._min_profile_review_len = min_profile_review_len
        self._min_eval_nonreview_ratings = min_eval_nonreview_ratings
        self._prompting_params = prompting_params.copy() if prompting_params is not None else {}

        # Ensure default prompting parameters and maintain backward-compatible aliases
        self._apply_prompting_param_defaults()

        # Initialize logger
        self._logger = logging.getLogger(__name__)

        # Set default prompting parameters
        self._logger.info(f"Prompting params: {self._prompting_params}")

        # Initialize random number generator
        self._seed = seed
        self._rng = np.random.RandomState(seed)

        # Initialize attributes
        self._train_users: list[UserT] | None = None
        self._test_users: list[UserT] | None = None
        self._val_users: list[UserT] | None = None
        self._test_users_profile_data: list[UserT] | None = None
        self._test_users_eval_data: list[UserT] | None = None
        self._val_users_profile_data: list[UserT] | None = None
        self._val_users_eval_data: list[UserT] | None = None
        self._is_initialized: bool = False
        self._item_cache: dict[str, ItemT] = {}

    def _apply_prompting_param_defaults(self) -> None:
        """Populate prompting parameters with canonical defaults and aliases."""

        for key, value in self.DEFAULT_PROMPTING_PARAMS.items():
            self._prompting_params.setdefault(key, value)

        for alias_key, canonical_key in self.PROMPTING_PARAM_ALIASES.items():
            if alias_key in self._prompting_params and canonical_key not in self._prompting_params:
                self._prompting_params[canonical_key] = self._prompting_params[alias_key]
            elif alias_key not in self._prompting_params and canonical_key in self._prompting_params:
                self._prompting_params[alias_key] = self._prompting_params[canonical_key]

    def _get_item_from_interaction(     # noqa: C901
        self,
        interaction: InteractionT,
        *,
        fallback_user: UserT | None = None,
    ) -> ItemT:
        """Resolve the item associated with a given interaction."""

        item_id = interaction.get_item_id()
        if item_id is None:
            raise ValueError("Interaction does not expose an item_id attribute.")

        cached_item = self._item_cache.get(item_id)
        if cached_item is not None:
            return cached_item

        try:
            item = self.db.items_map[item_id]
        except KeyError:
            item = None

        if item is None and fallback_user is not None:
            for candidate in getattr(fallback_user, "items", []):
                if candidate.get_item_id() == item_id:
                    item = candidate
                    break

        if item is None:
            for candidate in self.db.items:
                if candidate.get_item_id() == item_id:
                    item = candidate
                    break

        if item is None:
            raise KeyError(
                f"Unable to locate item with id '{item_id}' for interaction '{interaction.get_interaction_id()}'."
            )

        self._item_cache[item_id] = item
        return item

    @staticmethod
    def _get_item_popularity(item: ItemT) -> float:
        """Heuristic popularity metric for sampling negative items."""

        candidate_attrs = (
            "popularity",
            "ratings_count",
            "rating_number",
            "rating_count",
            "review_count",
            "num_reviews",
            "text_reviews_count",
        )

        for attr in candidate_attrs:
            value = getattr(item, attr, None)
            if value is None:
                continue

            try:
                return float(value)
            except (TypeError, ValueError):
                continue

        details = getattr(item, "details", None)
        if callable(details):
            item_details = details()
            for key in ("popularity", "ratings_count", "rating_count", "review_count", "num_reviews"):
                value = item_details.get(key) if isinstance(item_details, dict) else None
                if value is None:
                    continue
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue

        return 0.0

    def initialize_users_split(self) -> None:
        """Initializes the train/val/test split of users, and parses eval users.

        The three sets are strictly exclusive and non-overlapping.
        """
        # Split users into train/val/test sets
        self._train_users, self._val_users, self._test_users = self._train_val_test_split_users(
            users=self._db.users,
            test_frac=self._test_frac,
            validation_frac=self._validation_frac,
            n_test_users=self._n_test_users,
            n_validation_users=self._n_validation_users,
        )

        # Optional: subsample train users to a fixed cap. Intentionally applied
        # AFTER the 3-way split so that test/val user sets (and hence the split
        # hash + cached eval-point artifacts) are unaffected.
        if self._n_train_users is not None:
            if self._n_train_users >= len(self._train_users):
                self._logger.warning(
                    "n_train_users=%d >= available train users=%d; training on the full train set.",
                    self._n_train_users, len(self._train_users),
                )
            else:
                idx = self._rng.choice(
                    len(self._train_users), size=self._n_train_users, replace=False,
                )
                idx.sort()
                self._train_users = [self._train_users[i] for i in idx]
                self._logger.info(
                    "Subsampled train users to %d (seed=%d).",
                    len(self._train_users), self._seed,
                )

        # Optional: subsample train users until a target interaction count is
        # reached. Shuffles in the seeded RNG, accumulates one user at a time,
        # and stops on the first user whose inclusion brings the cumulative
        # interaction count to >= the target (small overshoot, bounded by the
        # last user's interactions). Like n_train_users, applied AFTER the
        # 3-way split so eval-point artifacts remain reusable.
        if self._n_train_interactions is not None:
            target = self._n_train_interactions
            shuffled_idx = self._rng.permutation(len(self._train_users))
            kept_positions: list[int] = []
            cumulative = 0
            for pos in shuffled_idx:
                user = self._train_users[pos]
                cumulative += len(user.get_interactions_sorted())
                kept_positions.append(int(pos))
                if cumulative >= target:
                    break
            if cumulative < target:
                self._logger.warning(
                    "n_train_interactions=%d > available train interactions=%d "
                    "across %d users; training on the full train set.",
                    target, cumulative, len(self._train_users),
                )
            kept_positions.sort()
            self._train_users = [self._train_users[i] for i in kept_positions]
            self._n_train_interactions_actual = cumulative
            self._n_train_users_actual = len(self._train_users)
            self._logger.info(
                "Subsampled train users to %d users / %d interactions "
                "(target=%d, seed=%d).",
                self._n_train_users_actual,
                self._n_train_interactions_actual,
                target,
                self._seed,
            )

        # Split each eval-set user into two `User` objects: a `user_profile` and a `user_eval`;
        # `user_profile` has the profile interactions, and `user_eval` has the eval interactions
        # 1. Test users
        self._test_users_profile_data = []
        self._test_users_eval_data = []
        for user in self._test_users:
            user_profile, user_eval = user.split_into_user_profile_and_eval_data(
                min_review_length=self._min_profile_review_len,
            )

            self._test_users_profile_data.append(user_profile)
            self._test_users_eval_data.append(user_eval)
        assert user_profile.get_user_id() == user_eval.get_user_id() == user.get_user_id()

        # 2. Validation users
        self._val_users_profile_data = []
        self._val_users_eval_data = []
        for user in (self._val_users or []):
            user_profile, user_eval = user.split_into_user_profile_and_eval_data(
                min_review_length=self._min_profile_review_len,
            )
            self._val_users_profile_data.append(user_profile)
            self._val_users_eval_data.append(user_eval)
        assert user_profile.get_user_id() == user_eval.get_user_id() == user.get_user_id()

        # Unlink item-level reviews from eval users so their feedback does not
        # accidentally show up in item descriptions.
        self.unlink_item_reviews_from_eval_users()

        # Set initialized flag
        self._is_initialized = True

    @property
    def details(self) -> dict[str, Any]:
        """Get the details of the train/test split.

        Includes ``n_train_users`` / ``n_train_interactions`` when set —
        both are intentionally absent from :attr:`hash_details` because
        subsampling train users does not change eval-point contents
        (generation only depends on test/val users). Keeping them out of
        the hash preserves eval-point artifact reuse across ablation
        variants; keeping them in ``details`` makes them available to
        downstream consumers (e.g. summarization/grouping) that need to
        distinguish CF runs with different training-set sizes. For
        ``n_train_interactions``, the achieved counts
        (``n_train_interactions_actual``, ``n_train_users_actual``) are
        also exposed so plots can show the actual rather than target
        value.
        """
        d = {
            **self.hash_details,
            "prompting_params": self.prompting_params,
        }
        if self._n_train_users is not None:
            d["n_train_users"] = self._n_train_users
        if self._n_train_interactions is not None:
            d["n_train_interactions"] = self._n_train_interactions
            d["n_train_interactions_actual"] = self._n_train_interactions_actual
            d["n_train_users_actual"] = self._n_train_users_actual
        return d

    @property
    def hash_details(self) -> dict[str, Any]:
        """Get the subset of fields used to compute :meth:`hash`.

        Notes
        -----
        This is intentionally **stricter** than :attr:`details`. In particular,
        it excludes ``prompting_params`` because prompting/model/runtime settings
        must not affect the identity of the underlying train/test/validation
        split. Split identity should be fully determined by:

        - the database contents (``db_hash``)
        - the split fractions (``target_test_frac``, ``target_val_frac``)
        - the user count caps (``n_test_users``, ``n_validation_users``)
        - the filtering thresholds (``min_*``)
        - the random seed (``seed``)

        The ``n_test_users`` and ``n_validation_users`` keys are only included
        when they are not ``None``, preserving backward-compatible hashes for
        configurations that rely solely on fractions.

        Returns
        -------
        dict[str, Any]
            Dictionary of fields used to compute the split hash.
        """
        d = {
            "class": self.__class__.__name__,
            "seed": self._seed,
            "target_test_frac": self._test_frac,
            "target_val_frac": self._validation_frac,
            "min_profile_reviews": self._min_profile_reviews,
            "min_profile_review_len": self._min_profile_review_len,
            "min_eval_nonreview_ratings": self._min_eval_nonreview_ratings,
            "db_hash": self._db.hash(),
        }
        if self._n_test_users is not None:
            d["n_test_users"] = self._n_test_users
        if self._n_validation_users is not None:
            d["n_validation_users"] = self._n_validation_users
        return d

    def hash(self) -> str:
        """Hash the evaluation data generator.

        Returns
        -------
        str
            A deterministic hash of the split configuration. Note that this
            hash captures the initialization parameters but not the generation
            parameters passed to :meth:`generate_evaluation_data_points`.
            Use :meth:`generation_hash` to obtain a hash that includes
            generation-time parameters.
        """
        return hash_dict(self.hash_details)

    def generation_details(self, **generation_params) -> dict[str, Any]:
        """Get details including both split config and generation parameters.

        Parameters
        ----------
        **generation_params
            The parameters passed to :meth:`generate_evaluation_data_points`.
            Subclasses should override this method to specify which parameters
            are relevant for hashing.

        Returns
        -------
        dict[str, Any]
            Combined dictionary of split details and generation parameters.
        """
        return {
            **self.hash_details,
            "prompting_params": self.prompting_params_for_hash,
            "generation_params": generation_params,
        }

    def generation_hash(self, **generation_params) -> str:
        """Hash the evaluation data generator including generation parameters.

        This provides a complete hash that uniquely identifies a specific
        set of generated evaluation points, including both the split
        configuration and the parameters used during generation.

        Parameters
        ----------
        **generation_params
            The parameters passed to :meth:`generate_evaluation_data_points`.

        Returns
        -------
        str
            A deterministic hash of the complete generation configuration.
        """
        return hash_dict(self.generation_details(**generation_params))

    @property
    def db(self) -> BaseDB[UserT, ItemT, InteractionT]:
        return self._db

    @property
    def train_users(self) -> list[UserT]:
        assert self.is_initialized, "Train/test users not initialized"
        assert self._train_users is not None
        return self._train_users

    @property
    def test_users(self) -> list[UserT]:
        assert self.is_initialized, "Train/test users not initialized"
        assert self._test_users is not None
        return self._test_users

    @property
    def val_users(self) -> list[UserT]:
        assert self.is_initialized, "Train/test users not initialized"
        assert self._val_users is not None
        return self._val_users

    @property
    def test_users_profile_data(self) -> list[UserT]:
        """Fetch the review history used to profile test users."""
        assert self.is_initialized, "Train/test users not initialized"
        assert self._test_users_profile_data is not None
        return self._test_users_profile_data

    @property
    def test_users_eval_data(self) -> list[UserT]:
        """Fetch the rating history used to evaluate test users."""
        assert self.is_initialized, "Train/test users not initialized"
        assert self._test_users_eval_data is not None
        return self._test_users_eval_data

    @property
    def val_users_profile_data(self) -> list[UserT]:
        """Fetch the review history used to profile validation users."""
        assert self.is_initialized, "Train/test users not initialized"
        assert self._val_users_profile_data is not None
        return self._val_users_profile_data

    @property
    def val_users_eval_data(self) -> list[UserT]:
        """Fetch the rating history used to evaluate validation users."""
        assert self.is_initialized, "Train/test users not initialized"
        assert self._val_users_eval_data is not None
        return self._val_users_eval_data

    @property
    def prompting_params(self) -> dict[str, Any]:
        return self._prompting_params

    @property
    def prompting_params_for_hash(self) -> dict[str, Any]:
        """Return the subset of prompting parameters that affect prompt text.

        Notes
        -----
        ``EvalDataSplit`` stores a free-form ``prompting_params`` dictionary that
        is commonly populated from CLI ``--eval-param`` settings. In practice
        those dictionaries often include mixed concerns, e.g.:
        - ``eval_*``: split constraints (used by the split itself)
        - ``data_*``: evaluation-point sampling options (passed as generation params)
        - ``model_*``: runtime / API / model configuration (should not affect hashes)
        - ``item_*`` / ``book_*`` / ``user_*`` / ``question_text`` / prompt header keys:
          prompt text shaping (should affect generation hashes)

        The split hash (:meth:`hash`) excludes prompting parameters.
        For the generation hash (:meth:`generation_hash`), we want changes in
        prompt text shaping to produce different hashes, but we explicitly do
        **not** want runtime/model knobs (e.g. ``model_temperature``) to change
        the generation hash.

        Returns
        -------
        dict[str, Any]
            Dictionary containing only prompt-shaping keys.
        """
        allowed_prefixes = ("item", "book", "user")
        allowed_exact_keys = (
            "question_text",
            "prompt_style",
            "user_profile_header",
            "item_header",
        )
        filtered: dict[str, Any] = {}
        for key, value in self._prompting_params.items():
            if key in allowed_exact_keys:
                filtered[key] = value
                continue
            for prefix in allowed_prefixes:
                if key == prefix or key.startswith(f"{prefix}_"):
                    filtered[key] = value
                    break
        return filtered

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized

    def _train_val_test_split_users(
        self,
        users: list[UserT],
        *,
        test_frac: float,
        validation_frac: float,
        n_test_users: int | None = None,
        n_validation_users: int | None = None,
    ) -> tuple[list[UserT], list[UserT], list[UserT]]:
        """Split users into train/val/test sets (exclusive and non-overlapping).

        Parameters
        ----------
        users : list[User]
            All users.
        test_frac : float
            Fraction of users to include in the test set.
        validation_frac : float
            Fraction of users to include in the validation set.
        n_test_users : int or None, optional
            Hard cap on the number of test users. When provided, the target
            count is ``min(int(len(users) * test_frac), n_test_users)``.
        n_validation_users : int or None, optional
            Hard cap on the number of validation users. When provided, the
            target count is ``min(int(len(users) * validation_frac),
            n_validation_users)``.

        Returns
        -------
        train_users : list[User]
            Users assigned to training.
        val_users : list[User]
            Users assigned to validation.
        test_users : list[User]
            Users assigned to testing.
        """
        assert 0.0 <= test_frac <= 1.0 and 0.0 <= validation_frac <= 1.0 and test_frac + validation_frac <= 1.0, \
            "Invalid split fractions: require test_frac >= 0, val_frac >= 0 and test_frac + val_frac <= 1"

        target_n_test = int(len(users) * test_frac)
        target_n_val = int(len(users) * validation_frac)

        # Apply hard caps from n_test_users / n_validation_users
        if n_test_users is not None:
            target_n_test = min(target_n_test, n_test_users)
        if n_validation_users is not None:
            target_n_val = min(target_n_val, n_validation_users)

        users_arr: np.ndarray = np.asarray(users)
        shuffled_indices = self._rng.permutation(len(users_arr))

        test_indices: list[int] = []
        val_indices: list[int] = []

        for idx in shuffled_indices:
            if len(test_indices) >= target_n_test and len(val_indices) >= target_n_val:
                break

            user = users_arr[idx]
            if not self._check_or_make_valid_eval_user(user=user, update_user_inplace=True):
                continue

            # Fill test set first, then val set
            if len(test_indices) < target_n_test:
                test_indices.append(idx)
            elif len(val_indices) < target_n_val:
                val_indices.append(idx)

        if len(test_indices) < target_n_test or len(val_indices) < target_n_val:
            self._logger.error(
                f"Did not reach target sizes: test {len(test_indices)}/{target_n_test}, "
                f"val {len(val_indices)}/{target_n_val}."
            )

        is_test = np.zeros(len(users_arr), dtype=bool)
        is_val = np.zeros(len(users_arr), dtype=bool)
        is_test[test_indices] = True
        is_val[val_indices] = True

        test_users = users_arr[is_test]
        val_users = users_arr[is_val]
        train_users = users_arr[~(is_test | is_val)]

        # Log split stats
        n_test_inter = sum(len(u.get_interactions_sorted()) for u in test_users)
        n_val_inter = sum(len(u.get_interactions_sorted()) for u in val_users)
        n_train_inter = sum(len(u.get_interactions_sorted()) for u in train_users)
        total_inter = n_train_inter + n_val_inter + n_test_inter
        split_summary = self.get_eval_data_split_summary(
            train_users=train_users,
            val_users=val_users,
            test_users=test_users,
        )

        self._logger.info(
            f"Split {len(users_arr)} users into "
            f"{len(train_users)} ({len(train_users) / len(users_arr):.1%}) train, "
            f"{len(val_users)} ({len(val_users) / len(users_arr):.1%}) val, and "
            f"{len(test_users)} ({len(test_users) / len(users_arr):.1%}) test users.\n"
            f"Train users have {n_train_inter} ({n_train_inter / total_inter:.1%}) interactions,\n"
            f"Val users have {n_val_inter} ({n_val_inter / total_inter:.1%}) interactions,\n"
            f"Test users have {n_test_inter} ({n_test_inter / total_inter:.1%}) interactions.\n"
            f"Eval-eligible users have at least {self._min_profile_reviews} reviews with at least "
            f"{self._min_profile_review_len} characters.\n"
            f"Split summary stats: {split_summary}"
        )

        return list(train_users), list(val_users), list(test_users)

    def get_eval_data_split_summary(
        self,
        *,
        train_users: Sequence[UserT] | None = None,
        val_users: Sequence[UserT] | None = None,
        test_users: Sequence[UserT] | None = None,
    ) -> dict[str, Any]:
        """Return summary statistics for the dataset and eval data split.

        Parameters
        ----------
        train_users : Sequence[User], optional
            Users assigned to the training split. Defaults to initialized split
            users when available.
        val_users : Sequence[User], optional
            Users assigned to the validation split. Defaults to initialized split
            users when available.
        test_users : Sequence[User], optional
            Users assigned to the test split. Defaults to initialized split
            users when available.

        Returns
        -------
        dict[str, Any]
            Summary statistics for the dataset and the train/val/test split.
        """
        if train_users is None:
            if self._train_users is None:
                raise RuntimeError("Train users are not available; initialize the split or pass train_users.")
            train_users = self._train_users
        if val_users is None:
            if self._val_users is None:
                raise RuntimeError("Validation users are not available; initialize the split or pass val_users.")
            val_users = self._val_users
        if test_users is None:
            if self._test_users is None:
                raise RuntimeError("Test users are not available; initialize the split or pass test_users.")
            test_users = self._test_users

        def safe_fraction(part: int, total: int) -> float:
            return part / total if total > 0 else 0.0

        def collect_split_stats(users: Sequence[UserT]) -> dict[str, int]:
            user_list = list(users)
            item_ids: set[str] = set()
            total_interactions = 0
            profile_interactions = 0
            total_reviews = 0
            profile_reviews = 0

            for user in user_list:
                for interaction in user.get_interactions_sorted():
                    total_interactions += 1
                    item_id = interaction.get_item_id()
                    if item_id is not None:
                        item_ids.add(item_id)

                    review_text = interaction.get_review_text()
                    if review_text is not None:
                        total_reviews += 1
                        if len(review_text) >= self._min_profile_review_len:
                            profile_reviews += 1
                            profile_interactions += 1

            eval_interactions = total_interactions - profile_interactions

            return {
                "users": len(user_list),
                "items": len(item_ids),
                "interactions_profile": profile_interactions,
                "interactions_eval": eval_interactions,
                "interactions_total": total_interactions,
                "reviews_profile": profile_reviews,
                "reviews_total": total_reviews,
            }

        dataset_stats = collect_split_stats(self._db.users)
        train_stats = collect_split_stats(train_users)
        val_stats = collect_split_stats(val_users)
        test_stats = collect_split_stats(test_users)

        split_users_total = train_stats["users"] + val_stats["users"] + test_stats["users"]
        split_interactions_total = (
            train_stats["interactions_total"] + val_stats["interactions_total"] + test_stats["interactions_total"]
        )

        return {
            "dataset": dataset_stats,
            "eval_split": {
                "criteria": {
                    "test_frac": self._test_frac,
                    "validation_frac": self._validation_frac,
                    "min_profile_reviews": self._min_profile_reviews,
                    "min_profile_review_len": self._min_profile_review_len,
                    "min_eval_nonreview_ratings": self._min_eval_nonreview_ratings,
                },
                "users": {
                    "total": split_users_total,
                    "train": {
                        "count": train_stats["users"],
                        "fraction": safe_fraction(train_stats["users"], split_users_total),
                    },
                    "validation": {
                        "count": val_stats["users"],
                        "fraction": safe_fraction(val_stats["users"], split_users_total),
                    },
                    "test": {
                        "count": test_stats["users"],
                        "fraction": safe_fraction(test_stats["users"], split_users_total),
                    },
                },
                "interactions": {
                    "total": split_interactions_total,
                    "train": {
                        "count": train_stats["interactions_total"],
                        "fraction": safe_fraction(train_stats["interactions_total"], split_interactions_total),
                    },
                    "validation": {
                        "count": val_stats["interactions_total"],
                        "fraction": safe_fraction(val_stats["interactions_total"], split_interactions_total),
                    },
                    "test": {
                        "count": test_stats["interactions_total"],
                        "fraction": safe_fraction(test_stats["interactions_total"], split_interactions_total),
                    },
                },
                "splits": {
                    "train": train_stats,
                    "validation": val_stats,
                    "test": test_stats,
                },
            },
        }

    @staticmethod
    def _summarize_distribution(
        values: Sequence[float],
        *,
        clip_percentile: float = 99.0,
        n_bins: int = 60,
    ) -> dict[str, Any]:
        """Summarize a 1-D numeric sample into JSON-serializable statistics.

        Returns summary moments, a rich set of percentiles, and a fixed-width
        histogram (bin edges + counts). The histogram range is clipped at
        ``clip_percentile`` to keep heavy-tailed distributions (e.g. review
        lengths) legible; the count of samples beyond the clip is reported
        separately as ``n_overflow`` so no mass is silently dropped.

        Parameters
        ----------
        values : Sequence[float]
            The sample to summarize.
        clip_percentile : float, optional
            Upper percentile used as the histogram's right edge (default 99).
        n_bins : int, optional
            Number of histogram bins within the clipped range (default 60).

        Returns
        -------
        dict[str, Any]
            Distribution summary with ``n``, ``sum``, ``mean``, ``std``,
            ``min``, ``max``, ``percentiles`` and ``histogram`` keys.
        """
        arr = np.asarray(list(values), dtype=np.float64)
        if arr.size == 0:
            return {
                "n": 0,
                "sum": 0.0,
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
                "percentiles": {},
                "histogram": {
                    "bin_edges": [],
                    "counts": [],
                    "clip_percentile": clip_percentile,
                    "n_overflow": 0,
                },
            }

        percentiles = {
            f"p{int(p)}": float(np.percentile(arr, p)) for p in (1, 5, 25, 50, 75, 95, 99)
        }
        lo = float(arr.min())
        upper = float(np.percentile(arr, clip_percentile))
        if upper <= lo:
            upper = lo + 1.0
        counts, edges = np.histogram(arr, bins=n_bins, range=(lo, upper))
        n_overflow = int((arr > upper).sum())

        return {
            "n": int(arr.size),
            "sum": float(arr.sum()),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": lo,
            "max": float(arr.max()),
            "percentiles": percentiles,
            "histogram": {
                "bin_edges": [float(e) for e in edges],
                "counts": [int(c) for c in counts],
                "clip_percentile": clip_percentile,
                "n_overflow": n_overflow,
            },
        }

    def _collect_detailed_stats(self, users: Sequence[UserT]) -> dict[str, Any]:
        """Collect detailed per-representation statistics for a set of users.

        Performs a single pass over the users' interactions, accumulating the
        counts used by :meth:`get_eval_data_split_summary` (so the basic totals
        stay consistent) plus the per-user / per-item / review-length
        distributions needed for the paper appendix.

        Profile vs. eval interactions follow the same convention as
        :meth:`get_eval_data_split_summary`: an interaction counts as a profile
        interaction when its review text is at least
        ``min_profile_review_len`` characters long.

        Parameters
        ----------
        users : Sequence[User]
            The users to summarize (e.g. a split, or a profile/eval view).

        Returns
        -------
        dict[str, Any]
            Counts (shared, Text, Interactions) plus distribution summaries:
            ``interactions_per_user``, ``reviews_per_user``,
            ``interactions_per_item``, ``review_length_chars`` and
            ``review_length_words`` over *all* text reviews, plus the
            min-length-filtered counterparts (``reviews_min_len_total``,
            ``reviews_min_len_per_user``, ``review_length_chars_min_len``,
            ``review_length_words_min_len``) over only reviews at least
            ``min_profile_review_len`` characters long — the reviews the Text
            representation actually uses, counted the same way for train and
            eval users.
        """
        user_list = list(users)
        n_users = len(user_list)

        per_user_interactions: list[int] = []
        per_user_reviews: list[int] = []
        per_user_minlen_reviews: list[int] = []
        review_len_chars: list[int] = []
        review_len_words: list[int] = []
        minlen_review_len_chars: list[int] = []
        minlen_review_len_words: list[int] = []
        item_degree: dict[str, int] = {}

        total_interactions = 0
        profile_interactions = 0
        total_reviews = 0
        profile_reviews = 0
        threshold = self._min_profile_review_len

        for user in user_list:
            user_interactions = 0
            user_reviews = 0
            user_minlen_reviews = 0
            for interaction in user.get_interactions_sorted():
                user_interactions += 1
                total_interactions += 1

                item_id = interaction.get_item_id()
                if item_id is not None:
                    item_degree[item_id] = item_degree.get(item_id, 0) + 1

                review_text = interaction.get_review_text()
                if review_text is not None:
                    total_reviews += 1
                    user_reviews += 1
                    n_chars = len(review_text)
                    n_words = len(review_text.split())
                    review_len_chars.append(n_chars)
                    review_len_words.append(n_words)
                    # Reviews that pass the min-length filter actually used by
                    # the Text representation (the same threshold that defines a
                    # profile review for eval users). Counted uniformly here for
                    # train AND eval users so the Text stats reflect only the
                    # reviews the text-based model would use.
                    if n_chars >= threshold:
                        profile_reviews += 1
                        profile_interactions += 1
                        user_minlen_reviews += 1
                        minlen_review_len_chars.append(n_chars)
                        minlen_review_len_words.append(n_words)

            per_user_interactions.append(user_interactions)
            per_user_reviews.append(user_reviews)
            per_user_minlen_reviews.append(user_minlen_reviews)

        eval_interactions = total_interactions - profile_interactions
        n_items = len(item_degree)
        density = total_interactions / (n_users * n_items) if (n_users and n_items) else 0.0

        return {
            "users": n_users,
            "items": n_items,
            "interactions_total": total_interactions,
            "interactions_profile": profile_interactions,
            "interactions_eval": eval_interactions,
            "reviews_total": total_reviews,
            "reviews_profile": profile_reviews,
            # Reviews passing the min-length filter (>= min_profile_review_len) —
            # the reviews the Text representation actually uses. Equals
            # ``reviews_profile`` but named for the Text-representation context;
            # the raw all-text fields above are kept for reference.
            "reviews_min_len_total": profile_reviews,
            "min_profile_review_len": threshold,
            "density": density,
            "interactions_per_user": self._summarize_distribution(per_user_interactions),
            "reviews_per_user": self._summarize_distribution(per_user_reviews),
            "reviews_min_len_per_user": self._summarize_distribution(per_user_minlen_reviews),
            "interactions_per_item": self._summarize_distribution(list(item_degree.values())),
            "review_length_chars": self._summarize_distribution(review_len_chars),
            "review_length_words": self._summarize_distribution(review_len_words),
            "review_length_chars_min_len": self._summarize_distribution(minlen_review_len_chars),
            "review_length_words_min_len": self._summarize_distribution(minlen_review_len_words),
        }

    def get_appendix_statistics(self, *, include_dataset: bool = False) -> dict[str, Any]:
        """Return detailed dataset statistics for the paper appendix.

        Companion to :meth:`get_eval_data_split_summary` (which it does not
        modify). Reports, for each split and for the per-user profile/eval
        views of the test and validation splits, the shared counts plus the
        Text- and Interactions-representation distributions (review lengths,
        per-user interaction/review counts, per-item interaction degree).

        Notes
        -----
        - The training split is reported in full (training users are not split
          into profile/eval views; their interactions are used directly to
          train the Interactions/CF and Tabular representations).
        - The ``interactions_per_item`` distribution over the ``train`` split
          characterizes the full collaborative-filtering training pool; any
          ``n_train_interactions`` cap used by a specific CF model is a
          modeling choice recorded with that model, not a data property.

        Parameters
        ----------
        include_dataset : bool, optional
            When ``True``, also compute the (expensive) detailed statistics
            over the full database. Defaults to ``False`` because the ``train``
            split already accounts for nearly all users.

        Returns
        -------
        dict[str, Any]
            Nested statistics under ``criteria``, ``splits`` and
            ``profile_eval`` (and ``dataset`` when requested).
        """
        train_users = self.train_users
        val_users = self.val_users
        test_users = self.test_users

        statistics: dict[str, Any] = {
            "criteria": {
                "test_frac": self._test_frac,
                "validation_frac": self._validation_frac,
                "min_profile_reviews": self._min_profile_reviews,
                "min_profile_review_len": self._min_profile_review_len,
                "min_eval_nonreview_ratings": self._min_eval_nonreview_ratings,
                "seed": self._seed,
            },
            "splits": {
                "train": self._collect_detailed_stats(train_users),
                "validation": self._collect_detailed_stats(val_users),
                "test": self._collect_detailed_stats(test_users),
            },
            "profile_eval": {
                "validation": {
                    "profile": self._collect_detailed_stats(self.val_users_profile_data),
                    "eval": self._collect_detailed_stats(self.val_users_eval_data),
                },
                "test": {
                    "profile": self._collect_detailed_stats(self.test_users_profile_data),
                    "eval": self._collect_detailed_stats(self.test_users_eval_data),
                },
            },
        }

        if include_dataset:
            statistics["dataset"] = self._collect_detailed_stats(self._db.users)

        return statistics

    def _check_or_make_valid_eval_user(
        self,
        user: UserT,
        *,
        update_user_inplace: bool,
    ) -> bool:
        """Check if a user is a valid test user."""
        user = self._dedup_user_interactions_by_item(user)

        # Get number of valid reviews (that can be used for user's text profile)
        valid_reviews_ids = {
            r.review_id
            for r in user.get_interactions_sorted()
            if (
                r.get_review_text() is not None
                and len(r.get_review_text()) >= self._min_profile_review_len
            )
        }

        # Get number of valid ratings (that can be used for user's evaluation data)
        valid_ratings_ids = {
            i.review_id
            for i in user.get_interactions_sorted()
            if (i.is_item_rated and i.get_rating_value() is not None)
        }

        valid_nonreview_ratings_ids = valid_ratings_ids - valid_reviews_ids
        assert len(valid_nonreview_ratings_ids) + len(valid_reviews_ids) == len(valid_ratings_ids)  # sanity check

        # Check if user has enough valid text reviews
        if len(valid_reviews_ids) < self._min_profile_reviews:
            return False

        # NOTE: We're currently evaluating on "read"/"not-read" labels and not rating-related labels!
        # Therefore, we could use all items consumed instead of only those with explicit ratings...

        # Check if user has enough valid ratings
        # Number of ratings must >= min_eval_nonreview_ratings + min_profile_reviews
        if len(valid_ratings_ids) < self._min_eval_nonreview_ratings + self._min_profile_reviews:
            return False

        # Check if user has enough valid non-review ratings
        if len(valid_nonreview_ratings_ids) < self._min_eval_nonreview_ratings:

            # Otherwise, if requested `update_user_inplace=True`, we can move
            # some interactions from the profile pool (reviews) to the evaluation
            # pool (non-review ratings)
            if not update_user_inplace:
                return False

            # Number of missing non-review ratings
            nonreview_ratings_shortfall = self._min_eval_nonreview_ratings - len(valid_nonreview_ratings_ids)

            # We can discard text reviews to make it so non-review ratings >= min_eval_nonreview_ratings
            self._logger.debug(
                f"User {user.get_user_id()} has ({len(valid_nonreview_ratings_ids)} < "
                f"{self._min_eval_nonreview_ratings}) required non-review ratings; "
                f"Discarding {nonreview_ratings_shortfall} text reviews to make up the difference."
            )

            # Randomly select reviews to discard text (but keep the ratings)
            #
            # IMPORTANT (reproducibility):
            # `valid_reviews_ids`/`valid_ratings_ids` are sets, and converting a set to a list
            # is not deterministic across Python processes due to hash randomization.
            # If we feed that non-deterministic ordering into a seeded RNG, we can still
            # obtain different sampled elements across runs with the same seed.
            # Sorting stabilizes the candidate ordering so the RNG seed fully determines
            # the outcome.
            discard_candidates = sorted(valid_reviews_ids & valid_ratings_ids)
            reviews_to_discard = self._rng.choice(
                discard_candidates,
                size=nonreview_ratings_shortfall,
                replace=False,
            )

            # Discard the text reviews
            for review_id in reviews_to_discard:
                user._interactions_map[review_id] = user._interactions_map[review_id].delete_review_text()

            # Recursively check that the new user is valid (without updating the user in place)!
            # (just a sanity check, as this should always be true...)
            return self._check_or_make_valid_eval_user(user=user, update_user_inplace=False)

        return True

    def _dedup_user_interactions_by_item(self, user: UserT) -> UserT:
        """Keep the most recent interaction with each item."""
        interactions = user.get_interactions_sorted()
        latest_by_item: dict[Any, Any] = {}
        for inter in interactions:
            item_id = inter.item_id
            if item_id is None:
                continue
            prev = latest_by_item.get(item_id)
            if prev is None:
                latest_by_item[item_id] = inter
                continue
            prev_date = getattr(prev, "date", None)
            curr_date = getattr(inter, "date", None)
            if prev_date is None or (curr_date is not None and curr_date >= prev_date):
                latest_by_item[item_id] = inter

        if len(latest_by_item) == len(interactions):
            return user

        new_interactions = sorted(latest_by_item.values(), key=lambda x: getattr(x, "date", None) or 0)
        user._interactions_map = {it.review_id: it for it in new_interactions}
        user._populate_helper_attributes()

        removed = len(interactions) - len(new_interactions)
        if removed > 0:
            self._logger.warning(
                "Deduped user interactions: removed %s duplicate item entries for user_id=%s; kept most recent",
                removed,
                user.get_user_id(),
            )

        return user

    @abc.abstractmethod
    def generate_evaluation_data_points(
        self,
        **kwargs,
    ) -> Iterator[LLMEvalPoint]:
        raise NotImplementedError("generate_evaluation_data_points not implemented")

    def unlink_item_reviews_from_eval_users(self) -> None:
        """Unlink item-level interactions from evaluation users if possible."""

        if self._test_users is None:
            self._logger.warning("No test users to unlink from items")
            return

        eval_user_ids = {u.get_user_id() for u in self._test_users}
        if self._val_users:
            eval_user_ids.update({u.get_user_id() for u in self._val_users})

        for item in self.db.items:
            item.unlink_interactions_from_users(users=eval_user_ids)


class UserInteractionsEvalDataSplit(EvalDataSplit[UserT, ItemT, InteractionT]):
    """Generate evaluation data points based on test users' interactions.

    For each test user profile, a fixed set of candidate items is selected to
    evaluate the profile on. The evaluation set comprises:

    - Items that the user has rated and/or reviewed but were not used to
      construct the user profile.
    - Randomly selected items from the database, stratified by popularity
      percentile:
        - Select 10% of candidates from the top 10% most popular items, 10%
          from the next decile, and so on.
        - Popularity is defined via :meth:`_get_item_popularity`.
    - All randomly selected items must be disjoint from those already used to
      construct the user profile and those interacted with by the user.

    Each evaluation point is composed of a user profile and a list of candidate
    items. The goal is to predict which items from that list the user has
    interacted with.
    """

    DEFAULT_PROMPTING_PARAMS: ClassVar[dict[str, Any]] = {
        "item_max_reviews": 5,
        "item_show_rating": False,
    }

    def __init__(
        self,
        *,
        db: BaseDB[UserT, ItemT, InteractionT],
        test_frac: float = 0.01,
        validation_frac: float = 0.01,
        n_test_users: int | None = None,
        n_validation_users: int | None = None,
        n_train_users: int | None = None,
        n_train_interactions: int | None = None,
        min_profile_reviews: int = 5,
        min_profile_review_len: int = 100,
        min_eval_nonreview_ratings: int = 10,
        prompting_params: dict[str, Any] | None = None,
        seed: int = 42,
    ):
        """Construct a new `UserInteractionsEvalDataSplit`.

        Parameters
        ----------
        db : BaseDB
            Dataset database implementations following the BaseDB interface.
        test_frac : float, optional
            The fraction of users to use for test set.
        validation_frac : float, optional
            The fraction of users to use for validation set.
        n_test_users : int or None, optional
            Maximum number of test users. When set, the actual number of test
            users is ``min(int(n_total * test_frac), n_test_users)``. When
            ``None`` (default), only ``test_frac`` determines the count.
        n_validation_users : int or None, optional
            Maximum number of validation users. When set, the actual number of
            validation users is ``min(int(n_total * validation_frac),
            n_validation_users)``. When ``None`` (default), only
            ``validation_frac`` determines the count.
        n_train_users : int or None, optional
            Hard cap on the number of training users retained after the
            train/val/test split (subsampled uniformly at random, deterministic
            per ``seed``). When ``None`` (default), all train users are used.
            Mutually exclusive with ``n_train_interactions``.
        n_train_interactions : int or None, optional
            Target number of training interactions. When set, train users are
            shuffled (deterministic per ``seed``) and accumulated until the
            cumulative interaction count crosses the target. Mutually
            exclusive with ``n_train_users``.
        min_profile_reviews : int, optional
            The minimum number of text reviews a user must have to be used to
            create profiles for evaluation.
        min_profile_review_len : int, optional
            The minimum length of reviews used to create profiles for evaluation.
        min_eval_nonreview_ratings : int, optional
            The minimum number of non-review ratings a user must have to be
            included in the evaluation set.
        prompting_params : dict[str, Any], optional
            Additional parameters for constructing prompts, by default None.
        seed : int, optional
            The seed for the random number generator, by default 42.
        """
        # Set defaults for prompting parameters
        params = prompting_params.copy() if prompting_params is not None else {}
        for key, value in self.DEFAULT_PROMPTING_PARAMS.items():
            params.setdefault(key, value)

        super().__init__(
            db=db,
            test_frac=test_frac,
            validation_frac=validation_frac,
            n_test_users=n_test_users,
            n_validation_users=n_validation_users,
            n_train_users=n_train_users,
            n_train_interactions=n_train_interactions,
            min_profile_reviews=min_profile_reviews,
            min_profile_review_len=min_profile_review_len,
            min_eval_nonreview_ratings=min_eval_nonreview_ratings,
            prompting_params=params,
            seed=seed,
        )

    @classmethod
    def _check_users_have_text_profiles(cls, users: list[UserT] | UserT) -> bool:
        """Check if the given users have text profiles set."""
        if not isinstance(users, list):
            users = [users]

        for user in users:
            if user.text_profile is None or user.text_profile == "":
                return False
        return True

    def generation_details(
        self,
        *,
        n_users: int | None = None,
        shuffle_users: bool = True,
        label_prevalence: float = 0.2,
        sampling_strategy: Literal["random", "popularity_stratified", "popularity_weighted"] = "popularity_weighted",
        popularity_stratified_n_bins: int = 10,
        popularity_weighted_temperature: float = 1.0,
        filter_users_without_profiles: bool = True,
        eval_split: Literal["test", "validation"] = "test",
    ) -> dict[str, Any]:
        """Get details including both split config and generation parameters.

        Parameters
        ----------
        n_users : int, optional
            The number of users to sample from the selected split.
        shuffle_users : bool, optional
            Whether to shuffle the users.
        label_prevalence : float, optional
            The prevalence of positive labels in the evaluation data.
        sampling_strategy : {"random", "popularity_stratified", "popularity_weighted"}
            The strategy to use for sampling negative items.
        popularity_stratified_n_bins : int, optional
            The number of bins for popularity stratification.
        popularity_weighted_temperature : float, optional
            The temperature parameter for popularity-weighted sampling.
        filter_users_without_profiles : bool, optional
            Whether to filter out users without text profiles.
        eval_split : {"test", "validation"}, optional
            Which split to use for generating evaluation points.

        Returns
        -------
        dict[str, Any]
            Combined dictionary of split details and generation parameters.
        """
        generation_params = {
            "n_users": n_users,
            "shuffle_users": shuffle_users,
            "label_prevalence": label_prevalence,
            "sampling_strategy": sampling_strategy,
            "popularity_stratified_n_bins": popularity_stratified_n_bins,
            "popularity_weighted_temperature": popularity_weighted_temperature,
            "filter_users_without_profiles": filter_users_without_profiles,
            "eval_split": eval_split,
        }
        return {
            **self.hash_details,
            "prompting_params": self.prompting_params_for_hash,
            "generation_params": generation_params,
        }

    def generate_evaluation_data_points(
        self,
        *,
        n_users: int = None,
        shuffle_users: bool = True,
        label_prevalence: float = 0.2,
        sampling_strategy: Literal["random", "popularity_stratified", "popularity_weighted"] = "popularity_weighted",
        popularity_stratified_n_bins: int = 10,
        popularity_weighted_temperature: float = 1,
        filter_users_without_profiles: bool = True,
        eval_split: Literal["test", "validation"] = "test",
    ) -> Iterator[UserInteractionsEvalPoint[UserT, ItemT]]:
        """Generate evaluation data points based on users' interactions.

        NOTE:
        - We should use `test_users_eval` and not `test_users_profiles` for
        the evaluation data points!
        - The `test_users_profiles` are used to generate the users' text profiles.
        - The `test_users_eval` will be used to generate the evaluation data points.

        Parameters
        ----------
        n_users : int, optional
            The number of users to sample from the selected split.
        shuffle_users : bool, optional
            Whether to shuffle the users.
        label_prevalence : float, optional
            The prevalence of positive labels in the evaluation data.
        sampling_strategy : Literal["random", "popularity_stratified", "popularity_weighted"], optional
            The strategy to use for sampling the negative items.
            - `random`: Randomly sample negative items from the database.
            - `popularity_stratified`: Stratify the negative items by popularity
              and sample from each bin.
            - `popularity_weighted`: Sample negative items with probability
              proportional to their popularity.
        popularity_stratified_n_bins : int, optional
            The number of bins to stratify the negative items by popularity.
        popularity_weighted_temperature : float, optional
            The temperature parameter for popularity-weighted sampling.
        filter_users_without_profiles : bool, optional
            If True, only users with non-empty text profiles are included.
            If False, all users are used.
        eval_split : {"test", "validation"}, optional
            Which split to use for generating evaluation points. Default is "test".

        Yields
        ------
        Iterator[UserInteractionsEvalPoint]
            The generated evaluation data points.
        """
        if not self.is_initialized:
            raise RuntimeError("Train/test users not initialized")

        # Validate inputs
        assert sampling_strategy in ["random", "popularity_stratified", "popularity_weighted"], \
            "Invalid sampling strategy"
        assert eval_split in ("test", "validation"), "Invalid eval_split; expected 'test' or 'validation'"

        # Choose split sources
        if eval_split == "test":
            users_all = self.test_users
            users_profile_data = self.test_users_profile_data
            users_eval_data = self.test_users_eval_data
        elif eval_split == "validation":
            users_all = self.val_users or []
            users_profile_data = self.val_users_profile_data or []
            users_eval_data = self.val_users_eval_data or []
        else:
            raise ValueError(f"Invalid eval split: {eval_split}")

        # Get all user indices to potentially include for evaluation
        users_to_include_by_idx = list(range(len(users_all)))

        # Optionally filter out users without text profiles
        if filter_users_without_profiles:
            if not self._check_users_have_text_profiles([users_profile_data[i] for i in users_to_include_by_idx]):
                users_to_include_by_idx = [
                    i for i in users_to_include_by_idx
                    if self._check_users_have_text_profiles(users_profile_data[i])
                ]
                self._logger.warning(
                    "Some users do not have text profiles set; these will be disregarded "
                    f"(users with profiles = {len(users_to_include_by_idx)}/{len(users_all)})."
                )

        # Shuffle users
        if shuffle_users:
            users_to_include_by_idx = self._rng.permutation(users_to_include_by_idx)

        # Sub-sample users
        if n_users is not None:
            if n_users > len(users_to_include_by_idx):
                self._logger.warning(
                    f"Requested {n_users} users, but only {len(users_to_include_by_idx)} available. "
                    f"Using all available users."
                )
            else:
                users_to_include_by_idx = users_to_include_by_idx[:n_users]
                self._logger.info(f"Sub-sampling to {len(users_to_include_by_idx)} users for evaluation.")

        # Generate test points for each user
        for user_idx in users_to_include_by_idx:
            user_profile = users_profile_data[user_idx]
            user_eval = users_eval_data[user_idx]

            yield self._generate_user_eval_point(
                user_profile=user_profile,
                user_eval=user_eval,
                label_prevalence=label_prevalence,
                num_positive_eval_interactions=self._min_eval_nonreview_ratings,
                sampling_strategy=sampling_strategy,
                popularity_stratified_n_bins=popularity_stratified_n_bins,
                popularity_weighted_temperature=popularity_weighted_temperature,
            )

    def _generate_user_eval_point(    # noqa: C901
        self,
        *,
        user_profile: UserT,
        user_eval: UserT,
        label_prevalence: float,
        num_positive_eval_interactions: int,
        sampling_strategy: Literal["random", "popularity_stratified", "popularity_weighted"] = "popularity_weighted",
        popularity_stratified_n_bins: int = 10,
        popularity_weighted_temperature: float = 1,
    ) -> UserInteractionsEvalPoint[UserT, ItemT]:
        """Generate an evaluation data point for a given user.

        This assumes a text_profile is set for the user, which was generated
        using the interactions in `user_profile` with textual reviews. These
        interactions should match those of `interactions_used_for_text_profile`
        in `user_profile` and `user_eval`.

        Parameters
        ----------
        user_profile : BaseUser
            The user profile used to predict the interactions in `user_eval`.
        user_eval : BaseUser
            The user eval interactions used to generate the test point.
        label_prevalence : float
            The prevalence of positive labels in the evaluation data.
        num_positive_eval_interactions : int
            The number of positive labels in the evaluation data. The total
            number of eval samples in each `UserInteractionsEvalPoint` test
            point will be determined by `num_positive_eval_interactions` and
            `label_prevalence`.
        sampling_strategy : Literal["random", "popularity_stratified", "popularity_weighted"]
            The strategy to use for sampling the negative candidate items.
        popularity_stratified_n_bins : int
            The number of bins to stratify the negative items by popularity.
        popularity_weighted_temperature : float
            The temperature parameter for popularity-weighted sampling.

        Returns
        -------
        UserInteractionsEvalPoint
            The generated evaluation data point containing a set of candidate
            items where approximately `label_prevalence` of them are positive
            interactions (drawn from `user_eval`) and the remaining items are
            sampled from `db.items`.
        """
        assert user_profile.user_type == UserType.PROFILE, "Expected PROFILE user for profile data"
        assert user_eval.user_type == UserType.EVAL, "Expected EVAL user for evaluation data"

        positive_interactions = self._rng.choice(
            user_eval.get_interactions_sorted(),
            size=min(
                num_positive_eval_interactions,
                len(user_eval.get_interactions_sorted()),
            ),
            replace=False,
        )
        if isinstance(positive_interactions, np.ndarray):
            positive_interactions = positive_interactions.tolist()
        elif not isinstance(positive_interactions, list):
            value = positive_interactions.item() if hasattr(positive_interactions, "item") else positive_interactions
            positive_interactions = [value]

        positive_items: list[ItemT] = [
            self._get_item_from_interaction(inter, fallback_user=user_eval)
            for inter in positive_interactions
        ]

        num_positive = len(positive_items)
        total_eval_items = max(
            num_positive,
            math.ceil(num_positive / max(label_prevalence, np.finfo(float).eps)) if num_positive > 0 else 0,
        )
        num_negative_eval_interactions = max(total_eval_items - num_positive, 0)

        excluded_item_ids = {
            interaction.get_item_id()
            for interaction in itertools.chain(
                user_profile.get_interactions_sorted(),
                user_eval.get_interactions_sorted(),
            )
            if interaction.get_item_id() is not None
        }

        candidate_negative_items = [
            item
            for item in self.db.items
            if item.get_item_id() not in excluded_item_ids
        ]

        if num_negative_eval_interactions <= 0:
            negative_items: list[ItemT] = []
        elif sampling_strategy == "popularity_stratified":
            negative_items = self._sample_items_stratified_by_popularity(
                candidate_negative_items=candidate_negative_items,
                num_samples=num_negative_eval_interactions,
                num_bins=popularity_stratified_n_bins,
            )
        elif sampling_strategy == "popularity_weighted":
            negative_items = self._sample_items_popularity_weighted(
                candidate_negative_items=candidate_negative_items,
                num_samples=num_negative_eval_interactions,
                temperature=popularity_weighted_temperature,
            )
        elif sampling_strategy == "random":
            if len(candidate_negative_items) >= num_negative_eval_interactions:
                sampled = self._rng.choice(
                    candidate_negative_items,
                    size=num_negative_eval_interactions,
                    replace=False,
                )
                if isinstance(sampled, np.ndarray):
                    negative_items = sampled.tolist()
                elif isinstance(sampled, list):
                    negative_items = sampled
                else:
                    value = sampled.item() if hasattr(sampled, "item") else sampled
                    negative_items = [value]
            else:
                self._logger.error(
                    "Not enough negative items available; using all %s items.",
                    len(candidate_negative_items),
                )
                negative_items = candidate_negative_items
        else:
            raise ValueError(f"Invalid sampling strategy: {sampling_strategy}")

        eval_items: list[ItemT] = positive_items + negative_items
        labels: list[int] = [1] * len(positive_items) + [0] * len(negative_items)

        if eval_items:
            item_label_pairs = list(zip(eval_items, labels))
            self._rng.shuffle(item_label_pairs)
            eval_items, labels = zip(*item_label_pairs)
            eval_items = list(eval_items)
            labels = list(labels)
        else:
            eval_items = []
            labels = []

        return UserInteractionsEvalPoint(
            user_profile=user_profile,
            items=eval_items,
            labels=labels,
            prompting_params=self.prompting_params,
        )

    def _sample_items_stratified_by_popularity(    # noqa: C901
        self,
        *,
        candidate_negative_items: list[ItemT],
        num_samples: int,
        num_bins: int,
    ) -> list[ItemT]:
        """Sample items stratified by popularity."""

        if num_samples <= 0 or not candidate_negative_items:
            return []

        assert num_bins > 1, "Number of bins must be greater than 1"

        sorted_items = sorted(
            candidate_negative_items,
            key=self._get_item_popularity,
            reverse=False,
        )

        bins = np.array_split(sorted_items, num_bins) if sorted_items else []
        negatives_from_bins: list[ItemT] = []

        base = num_samples // num_bins
        remainder = num_samples % num_bins

        for i, bin_items in enumerate(bins):
            desired = base + (1 if i < remainder else 0)
            bin_list = bin_items.tolist() if hasattr(bin_items, "tolist") else list(bin_items)
            if not bin_list:
                continue
            if len(bin_list) <= desired:
                sampled_items = bin_list
            else:
                sampled = self._rng.choice(bin_list, size=desired, replace=False)
                if isinstance(sampled, np.ndarray):
                    sampled_items = sampled.tolist()
                elif isinstance(sampled, list):
                    sampled_items = sampled
                else:
                    value = sampled.item() if hasattr(sampled, "item") else sampled
                    sampled_items = [value]
            negatives_from_bins.extend(sampled_items)

        if len(negatives_from_bins) < num_samples:
            deficit = num_samples - len(negatives_from_bins)
            remaining_items = [item for item in candidate_negative_items if item not in negatives_from_bins]
            if len(remaining_items) >= deficit:
                sampled = self._rng.choice(remaining_items, size=deficit, replace=False)
                if isinstance(sampled, np.ndarray):
                    negatives_from_bins.extend(sampled.tolist())
                elif isinstance(sampled, list):
                    negatives_from_bins.extend(sampled)
                else:
                    value = sampled.item() if hasattr(sampled, "item") else sampled
                    negatives_from_bins.append(value)
            else:
                self._logger.error(
                    "Not enough negative items available in stratified sampling; using %s/%s.",
                    len(negatives_from_bins),
                    num_samples,
                )

        return negatives_from_bins[:num_samples]

    def _sample_items_popularity_weighted(
        self,
        *,
        candidate_negative_items: list[ItemT],
        num_samples: int,
        temperature: float,
    ) -> list[ItemT]:
        """Sample items using popularity-weighted sampling."""

        if num_samples <= 0 or not candidate_negative_items:
            return []

        num_candidates = len(candidate_negative_items)
        if num_candidates < num_samples:
            self._logger.error(
                "Not enough negative items available; requested %s but only %s available. Using all negatives.",
                num_samples,
                num_candidates,
            )
            return candidate_negative_items

        weights = np.array([self._get_item_popularity(item) for item in candidate_negative_items], dtype=float)

        if np.sum(weights) == 0:
            probabilities = np.ones_like(weights) / num_candidates
        else:
            epsilon = 1e-8
            effective_weights = np.exp(np.log(weights + epsilon) / max(temperature, epsilon))
            probabilities = effective_weights / np.sum(effective_weights)

        indices = self._rng.choice(num_candidates, size=num_samples, replace=False, p=probabilities)
        return [candidate_negative_items[i] for i in indices]
