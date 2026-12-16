import json
import logging
from pathlib import Path
from typing import Literal

from .commons import infer_dataset_tag_from_eval_data_split, sanitize_name
from .serialized_artifact_base import SerializedArtifactBase
from llms_for_md.eval_data import UserInteractionsEvalDataSplit
from llms_for_md.generic_data import BaseUser


class SerializedUserProfiles(SerializedArtifactBase[dict[str, dict]]):
    """Class to manage serialized user preference profiles.

    This class handles loading, saving, and applying user preference profiles to and from
    JSON format. It encapsulates the serialization logic for User objects and their profiles.

    Parameters
    ----------
    file_path : Path
        Path to the JSON file containing serialized user profiles

    Attributes
    ----------
    file_path : Path
        Path to the JSON file containing serialized user profiles
    data : dict[str, dict]
        Dictionary mapping user_id to serialized profile data
    """

    ARTIFACT_NAME = "user profiles"

    @classmethod
    def get_user_profiles_file_path(
        cls,
        user_profiles_dir: Path,
        eval_data_split: UserInteractionsEvalDataSplit,
        model_name: str,
        eval_split: Literal["test", "validation"] = "test",
    ) -> Path:
        """Get a standardized path to the user profiles file."""
        # Sanitize model name
        sanitized_model_name = sanitize_name(model_name)
        dataset_tag = infer_dataset_tag_from_eval_data_split(eval_data_split)

        return user_profiles_dir / (
            f"user_profiles_"
            f"{dataset_tag}_"
            f"{sanitized_model_name}_"
            f"{eval_split}_"
            f"{eval_data_split.hash()}.json"
        )

    def __init__(self, file_path: Path):
        """Initialize with the path to the JSON file.

        Parameters
        ----------
        file_path : Path
            Path to the JSON file containing serialized user profiles
        """
        super().__init__(file_path=file_path)
        self.data: dict[str, dict] = {}
        # Keep module logger name for existing logging expectations
        self._logger = logging.getLogger(__name__)

    def load(
        self,
        validate_against_eval_data_split: UserInteractionsEvalDataSplit | None = None,
        strict: bool = False,
    ) -> bool:
        """Load serialized user profiles from JSON file.

        Parameters
        ----------
        validate_against_eval_data_split : UserInteractionsEvalDataSplit, optional
            If provided, validates that the hash in the filename matches the hash
            of this eval data split. This ensures the loaded profiles were generated
            with the same configuration. If not provided, a warning is logged
            indicating that validation is skipped.
        strict : bool, optional
            If True, raises ValueError when hash validation fails. If False (default),
            logs a critical error but continues loading.

        Returns
        -------
        bool
            True if profiles were loaded, False if file doesn't exist.

        Raises
        ------
        ValueError
            If ``strict=True`` and the hash doesn't match.
        """
        expected_hash = (
            validate_against_eval_data_split.hash()
            if validate_against_eval_data_split is not None
            else None
        )
        ok, data = self._load_common(
            expected_hash=expected_hash,
            strict=strict,
            warn_if_validation_skipped=(
                "Loading user profiles without validation. Pass "
                "`validate_against_eval_data_split` to ensure consistency."
            ),
            read_func=lambda: json.loads(self.file_path.read_text()),
        )
        if ok and data is not None:
            self.data = data
        return ok

    def apply_to_users(self, users: list[BaseUser]) -> None:
        """Apply loaded profiles to a list of user objects in-place.

        Parameters
        ----------
        users : list[BaseUser]
            List of BaseUser objects to update with loaded profile data.
        """
        for user in users:
            if user.get_user_id() not in self.data:
                continue

            profile_data = self.data[user.get_user_id()]

            # Avoid noisy warnings by not re-setting identical profiles.
            # Only update if the user has no profile yet or if the stored
            # profile differs from what's currently set on the object.
            stored_text = profile_data.get("text_profile")
            stored_tags = profile_data.get("tags") or []
            stored_interactions = profile_data.get("interactions_used_for_text_profile", [])

            has_existing = user.text_profile is not None
            is_identical = all([
                (user.text_profile or "") == (stored_text or ""),
                (user.tags or []) == stored_tags,
                (user.interactions_used_for_text_profile or []) == stored_interactions,
            ])

            if not has_existing or not is_identical:
                user.set_text_profile(
                    text_profile=stored_text,
                    tags=profile_data.get("tags", None),
                    interactions_used_for_text_profile=stored_interactions,
                )

    def update_from_users(self, users: list[BaseUser]) -> None:
        """Update serialized data from a list of BaseUser objects.

        Parameters
        ----------
        users : list[BaseUser]
            List of User objects to serialize
        """
        for user in users:
            if user.text_profile is None:
                logging.warning(f"Skipping user_id={user.get_user_id()} - no text profile")
                continue

            self.data[user.get_user_id()] = {
                "user_id": user.get_user_id(),
                "text_profile": user.text_profile,
                "tags": user.tags,
                "interactions_used_for_text_profile": user.interactions_used_for_text_profile,
                "num_profile_interactions": len(user.interactions_used_for_text_profile or []),
            }

    def save(self):
        """Save serialized user profiles to JSON file.

        Creates parent directories if they don't exist.
        """
        self._ensure_parent_dir()
        with self.file_path.open("w") as f:
            json.dump(self.data, f, indent=4, sort_keys=True)
        self._logger.info(f"Saved {len(self.data)} user profiles to `{self.file_path.as_posix()}`")
