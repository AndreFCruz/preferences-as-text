"""LLM classifier implementations for the Goodreads and Amazon datasets."""
import numpy as np
from tqdm.auto import tqdm

from .llm_base import LLMClassifier, score_to_proba
from ..generic_data.user import BaseUser, UserType

from ..goodreads_data.prompts import (
    ITEM_INTERACTION_ANSWER_FORMAT,
    BOOK_USER_INTERACTION_SYSTEM_PROMPT,
    USER_PROFILE_ANSWER_FORMAT,
    USER_READING_PROFILE_SYSTEM_PROMPT,
)

from ..amazon_data.prompts import (
    PRODUCT_USER_INTERACTION_SYSTEM_PROMPT,
    USER_PRODUCT_PROFILE_SYSTEM_PROMPT,
)


class UserItemInteractionLLMClassifier(LLMClassifier):
    MAX_ANSWER_SCORE = 10

    def __init__(self, model_name: str, system_prompt: str, **kwargs):
        super().__init__(
            model_name=model_name,
            answer_regex=ITEM_INTERACTION_ANSWER_FORMAT,
            system_prompt=system_prompt,
            **kwargs,
        )

    def _get_score_from_text_answer(
        self,
        answer: str,
    ) -> np.ndarray:
        """Map a 0–``MAX_ANSWER_SCORE`` numeric answer to a 2-class probability."""
        return score_to_proba(answer, max_score=self.MAX_ANSWER_SCORE, logger=self._logger)


class UserProfileLLMGenerator(LLMClassifier):
    def __init__(self, model_name: str, system_prompt: str, **kwargs):
        super().__init__(
            model_name=model_name,
            answer_regex=USER_PROFILE_ANSWER_FORMAT,
            system_prompt=system_prompt,
            **kwargs,
        )

    def generate_user_text_profiles(
        self,
        users_profiles: list[BaseUser],
        *,
        use_only_text_reviews: bool = True,
        overwrite_existing_profiles: bool = False,
        min_review_length: int = 0,
        show_pbar: bool = True,
    ) -> list[BaseUser]:
        """Generates user text profiles and updates user objects IN-PLACE.

        If the user already has a text profile set, it will NOT be overwritten
        unless `overwrite_existing_profiles=True`.

        Parameters
        ----------
        users_profiles : list[BaseUser]
            The list of users to generate text profiles for.
        use_only_text_reviews : bool, optional
            Whether to use only text reviews when generating the text profile.
            Book interactions without a textual review are not used to generate
            the text profile.
        min_review_length : int, optional
            Minimum number of characters per review when selecting profile interactions.
        overwrite_existing_profiles : bool, optional
            Whether to overwrite existing profiles.
        show_pbar : bool, optional
            Whether to show a progress bar.

        Returns
        -------
        users_profiles : list[BaseUser]
            A list of users, each with their text profile attributes set.
        """
        # Guard: Profile generation must only run on PROFILE users
        if any(u.user_type != UserType.PROFILE for u in users_profiles):
            raise ValueError("UserProfileLLMGenerator expects PROFILE users as input")

        updated_users_profiles = []

        # Compute profiles for users
        pbar = tqdm(desc="Generating user profiles", total=len(users_profiles), disable=not show_pbar)
        for i in range(0, len(users_profiles), self.batch_size):
            batch_users = users_profiles[i: i + self.batch_size]

            # Determine who really needs a new profile
            if overwrite_existing_profiles:
                users_to_generate = list(batch_users)
            else:
                users_to_generate = [u for u in batch_users if not u.text_profile]

                # Log if skipping users due to pre-computed profiles
                if len(users_to_generate) < len(batch_users):
                    self._logger.info(
                        f"Skipping {len(batch_users) - len(users_to_generate)} users "
                        f"in batch {i // self.batch_size + 1} of {len(users_profiles) // self.batch_size}"
                    )

            # Only hit the LLM for those users
            if users_to_generate:
                # User profiles are updated in-place!
                self._generate_user_text_profiles_batch(
                    users_to_generate,
                    use_only_text_reviews=use_only_text_reviews,
                    min_review_length=min_review_length,
                )

            # batch_users now in-place updated where needed
            updated_users_profiles.extend(batch_users)
            pbar.update(len(batch_users))

        return updated_users_profiles

    def _generate_user_text_profiles_batch(
        self,
        users_batch: list[BaseUser],
        *,
        use_only_text_reviews: bool,
        min_review_length: int = 0,
    ) -> None:
        """Populate users' profile attributes *in-place*.

        Profile attributes are:
        - `text_profile`
        - `interactions_used_for_text_profile`
        - `tags`
        """

        # Generate user descriptions to feed into the LLM
        user_descriptions: list[str] = []
        user_included_interactions: list[list[str]] = []
        for u in users_batch:
            # Collect interaction IDs to include using a generic selector
            interaction_ids_to_include = self._select_interaction_ids(
                u,
                use_only_text_reviews=use_only_text_reviews,
                min_review_length=min_review_length,
            )

            if len(u.get_interactions_sorted()) != len(interaction_ids_to_include):
                self._logger.info(
                    f"User {u.get_user_id()} has {len(u.get_interactions_sorted())} interactions, "
                    f"but only {len(interaction_ids_to_include)} interactions are used "
                    f"for the text profile.")

            # Generate user description
            user_descriptions.append(
                u.describe(
                    interaction_ids_to_include=interaction_ids_to_include,
                )
            )
            user_included_interactions.append(interaction_ids_to_include)

        # Call the LLM
        user_profile_responses = self.complete_prompt_responses(
            user_descriptions,
            max_retries_invalid_answers=3,
        )

        # Update users with new profiles and included interactions
        for idx, user in enumerate(users_batch):

            # Skip updating if both fields are None (failed response)
            if user_profile_responses[idx] is None or any(r is None for r in user_profile_responses[idx]):
                self._logger.error(
                    "Skipping profile update for user_id=%s - no valid LLM response.",
                    user.get_user_id(),
                )
                continue

            comma_separated_tags, user_text_profile = user_profile_responses[idx]
            included_interaction_ids = user_included_interactions[idx]

            # Handle None for comma_separated_tags gracefully
            if comma_separated_tags is None or comma_separated_tags == "":
                tags = []
            else:
                tags = [t.strip() for t in comma_separated_tags.split(",")]

            user.set_text_profile(
                text_profile=user_text_profile,
                interactions_used_for_text_profile=included_interaction_ids,
                tags=tags,
            )

    def _select_interaction_ids(
        self,
        user: BaseUser,
        *,
        use_only_text_reviews: bool,
        min_review_length: int,
    ) -> list[str]:
        """Select interaction IDs to include for profile generation.

        Parameters
        ----------
        user : BaseUser
            The user whose interactions to filter.
        use_only_text_reviews : bool
            If True, include only interactions with text length >= min_review_length.
        min_review_length : int
            Minimum required text length for inclusion when filtering by text.

        Returns
        -------
        list[str]
            The selected interaction IDs.
        """
        if not use_only_text_reviews:
            return [i.get_interaction_id() for i in user.get_interactions_sorted()]

        selected: list[str] = []
        for interaction in user.get_interactions_sorted():
            text = interaction.get_review_text()
            if text is not None and len(text) >= min_review_length:
                selected.append(interaction.get_interaction_id())
        return selected


# **********
# GoodReads-specific classifier implementations
# **********


class GoodReadsUserItemInteractionLLMClassifier(UserItemInteractionLLMClassifier):
    """User-item interaction LLM classifier for GoodReads book recommendations."""

    def __init__(self, model_name: str, **kwargs):
        super().__init__(
            model_name=model_name,
            system_prompt=BOOK_USER_INTERACTION_SYSTEM_PROMPT,
            **kwargs,
        )


class GoodReadsUserProfileLLMGenerator(UserProfileLLMGenerator):
    """User preference profile generator for GoodReads users."""

    def __init__(self, model_name: str, **kwargs):
        super().__init__(
            model_name=model_name,
            system_prompt=USER_READING_PROFILE_SYSTEM_PROMPT,
            **kwargs,
        )


# **********
# Amazon-specific classifier implementations
# **********


class AmazonUserItemInteractionLLMClassifier(UserItemInteractionLLMClassifier):
    """User-item interaction LLM classifier for Amazon product recommendations.

    Parameters
    ----------
    model_name : str
        Name/path of the LLM to use.
    system_prompt : str, optional
        Override the default system prompt (e.g. for category-specific prompts).
    """

    def __init__(self, model_name: str, system_prompt: str | None = None, **kwargs):
        super().__init__(
            model_name=model_name,
            system_prompt=system_prompt or PRODUCT_USER_INTERACTION_SYSTEM_PROMPT,
            **kwargs,
        )


class AmazonUserProfileLLMGenerator(UserProfileLLMGenerator):
    """User preference profile generator for Amazon users.

    Parameters
    ----------
    model_name : str
        Name/path of the LLM to use.
    system_prompt : str, optional
        Override the default system prompt (e.g. for category-specific prompts).
    """

    def __init__(self, model_name: str, system_prompt: str | None = None, **kwargs):
        super().__init__(
            model_name=model_name,
            system_prompt=system_prompt or USER_PRODUCT_PROFILE_SYSTEM_PROMPT,
            **kwargs,
        )
