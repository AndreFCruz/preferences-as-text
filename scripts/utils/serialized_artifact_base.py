"""Shared helpers for loading serialized artifacts with filename-hash validation."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, ClassVar, Generic, TypeVar

T = TypeVar("T")


class SerializedArtifactBase(Generic[T]):
    """Base class for serialized artifacts with filename-hash validation."""

    ARTIFACT_NAME: ClassVar[str] = "artifact"

    # Pattern to extract the (final) hash component from standardized filenames.
    # Subclasses may override this if they need a different convention.
    FILENAME_HASH_PATTERN: ClassVar[Any] = re.compile(r"_([a-f0-9]{8,})\.(?:json|pkl)$")

    def __init__(self, file_path: Path):
        self.file_path = file_path
        self._logger = logging.getLogger(self.__class__.__name__)

    @classmethod
    def extract_hash_from_filename(cls, file_path: Path) -> str | None:
        """Extract the hash component from a standardized filename."""
        match = cls.FILENAME_HASH_PATTERN.search(file_path.name)
        return match.group(1) if match else None

    def _ensure_parent_dir(self) -> None:
        """Ensure the parent directory of ``self.file_path`` exists."""
        if not self.file_path.parent.exists():
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            self._logger.info(f"Created parent directory '{self.file_path.parent}'")

    def _validate_filename_hash(
        self,
        *,
        expected_hash: str,
        strict: bool,
    ) -> bool:
        """Validate the hash embedded in ``self.file_path.name``.

        Parameters
        ----------
        expected_hash : str
            Expected hash derived from the configuration that produced the artifact.
        strict : bool
            If True, raise ValueError on mismatch. If False, log and continue.

        Returns
        -------
        bool
            True if the filename hash matches ``expected_hash``, False otherwise.

        Raises
        ------
        ValueError
            If ``strict=True`` and the filename hash is missing or mismatched.
        """
        file_hash = self.extract_hash_from_filename(self.file_path)
        if file_hash is None:
            msg = (
                f"Cannot validate hash: filename '{self.file_path.name}' does not "
                f"contain a recognizable hash pattern. Expected hash: {expected_hash}"
            )
            if strict:
                raise ValueError(msg)
            self._logger.warning(msg)
            return False

        if file_hash != expected_hash:
            msg = (
                f"Hash mismatch for '{self.file_path.name}': "
                f"file hash '{file_hash}' != expected hash '{expected_hash}'. "
                "This may indicate the file was generated with different parameters."
            )
            if strict:
                raise ValueError(msg)
            self._logger.critical(msg)
            return False

        self._logger.info(
            f"Hash validation passed for '{self.file_path.name}' (hash='{file_hash}')"
        )
        return True

    def _load_common(
        self,
        *,
        expected_hash: str | None,
        strict: bool,
        warn_if_validation_skipped: str,
        read_func: Callable[[], T],
        post_load_hook: Callable[[T], None] | None = None,
    ) -> tuple[bool, T | None]:
        """Load an artifact if it exists, with optional filename-hash validation.

        Parameters
        ----------
        expected_hash : str | None
            Expected filename hash. If None, validation is skipped.
        strict : bool
            If True, raise ValueError on validation failure; otherwise log and load.
        warn_if_validation_skipped : str
            Warning message logged when ``expected_hash`` is None.
        read_func : Callable[[], T]
            Deserializer for ``self.file_path``.
        post_load_hook : Callable[[T], None] | None
            Optional post-processing hook.

        Returns
        -------
        tuple[bool, T | None]
            ``(loaded, data)`` where ``loaded`` is False iff the file is missing.

        Raises
        ------
        ValueError
            If ``strict=True`` and hash validation fails.
        """
        if not self.file_path.exists():
            print(
                f"No pre-computed {self.ARTIFACT_NAME} found at `{self.file_path.as_posix()}`"
            )
            return False, None

        if expected_hash is not None:
            self._validate_filename_hash(expected_hash=expected_hash, strict=strict)
        else:
            self._logger.warning(warn_if_validation_skipped)

        print(f"Loading pre-computed {self.ARTIFACT_NAME} from `{self.file_path}`...")
        data = read_func()
        if post_load_hook is not None:
            post_load_hook(data)
        return True, data
