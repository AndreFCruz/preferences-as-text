"""Module to serialize and deserialize evaluation points."""
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Literal

from .commons import infer_dataset_tag_from_eval_data_split, sanitize_name
from .serialized_artifact_base import SerializedArtifactBase
from llms_for_md.eval_data import (
    UserInteractionsEvalPoint,
    UserInteractionsEvalDataSplit,
)
from llms_for_md.eval_data.candidate_sets import eval_points_metadata


def check_amazon_metadata(points: Any, source: Any) -> dict[str, Any] | None:
    """Refuse eval points whose Amazon products have char-split metadata lists.

    A no-op for other datasets: if ``llms_for_md.amazon_data.schema`` was never imported, unpickling created no
    ``AmazonProduct``. See :func:`llms_for_md.amazon_data.integrity.check_eval_points`.
    """
    if "llms_for_md.amazon_data.schema" not in sys.modules:
        return None
    from llms_for_md.amazon_data.integrity import check_eval_points

    return check_eval_points(points, source=source)


class SerializedEvalPoints(SerializedArtifactBase[list[Any]]):
    """Class to manage serialized evaluation points.

    This class handles loading and saving evaluation points to and from pickle format
    to ensure the same evaluation points are used across runs. Works with any list
    of serializable evaluation point objects.

    Parameters
    ----------
    file_path : Path
        Path to the pickle file containing serialized evaluation points

    Attributes
    ----------
    file_path : Path
        Path to the pickle file containing serialized evaluation points
    data : list[Any]
        List of evaluation points (any serializable eval point objects)
    """

    ARTIFACT_NAME = "eval points"

    @classmethod
    def get_eval_points_file_path(
        cls,
        eval_points_dir: Path,
        eval_data_split: UserInteractionsEvalDataSplit,
        eval_data_points: list[UserInteractionsEvalPoint],
        model_name: str,
        generation_params: dict[str, Any] | None = None,
        eval_split: Literal["test", "validation"] = "test",
    ) -> Path:
        """Get a standardized path to the user profiles file."""
        # Sanitize model name
        sanitized_model_name = sanitize_name(model_name)
        dataset_tag = infer_dataset_tag_from_eval_data_split(eval_data_split)

        if generation_params is None:
            raise ValueError(
                "Missing `generation_params` for eval-points filename construction. "
                "This file name must include a hash that uniquely identifies the "
                "generated eval points. Pass the exact kwargs used for "
                "`eval_data_split.generate_evaluation_data_points(**generation_params)` "
                "so we can compute `eval_data_split.generation_hash(**generation_params)`."
            )

        generation_hash = eval_data_split.generation_hash(**generation_params)

        return (
            eval_points_dir
            / (
                f"eval-points_"
                f"{dataset_tag}_"
                f"{sanitized_model_name}_"
                f"{eval_split}_"
                f"seed-{eval_data_split._seed}_"
                f"n-users-{len(eval_data_points)}_"
                f"split-{eval_data_split.hash()}_"
                f"{generation_hash}.pkl"
            )
        )

    def __init__(self, file_path: Path):
        """Initialize with the path to the pickle file.

        Parameters
        ----------
        file_path : Path
            Path to the pickle file containing serialized evaluation points
        """
        super().__init__(file_path=file_path)
        self.data: list[Any] = []
        self._logger = logging.getLogger(__name__)

    def load(
        self,
        validate_against_eval_data_split: UserInteractionsEvalDataSplit | None = None,
        validate_against_generation_params: dict[str, Any] | None = None,
        strict: bool = False,
    ) -> bool:
        """Load serialized evaluation points from pickle file.

        Parameters
        ----------
        validate_against_eval_data_split : UserInteractionsEvalDataSplit, optional
            If provided (along with ``validate_against_generation_params``), validates
            that the hash in the filename matches ``eval_data_split.generation_hash(...)``.
            If not provided, a warning is logged indicating that validation is skipped.
        validate_against_generation_params : dict[str, Any], optional
            Generation parameters forwarded to ``eval_data_split.generation_hash``.
            This should exactly match the kwargs used to call
            ``eval_data_split.generate_evaluation_data_points`` (e.g. label prevalence,
            sampling strategy, n_users, eval_split, etc.). If omitted, validation is
            skipped (because split-only validation is insufficient for eval points).
        strict : bool, optional
            If True, raises ValueError when hash validation fails. If False (default),
            logs a critical error but continues loading.

        Returns
        -------
        bool
            True if eval points were loaded, False if file doesn't exist.

        Raises
        ------
        ValueError
            If ``strict=True`` and the hash doesn't match.
        """
        expected_hash: str | None
        warn_msg: str
        if (
            validate_against_eval_data_split is not None
            and validate_against_generation_params is not None
        ):
            expected_hash = validate_against_eval_data_split.generation_hash(
                **validate_against_generation_params
            )
            warn_msg = ""
        elif validate_against_eval_data_split is None:
            expected_hash = None
            warn_msg = (
                "Loading eval points without validation. Pass "
                "`validate_against_eval_data_split` and `validate_against_generation_params` "
                "to ensure consistency."
            )
        else:
            expected_hash = None
            warn_msg = (
                "Loading eval points without validation because generation parameters "
                "were not provided. Pass `validate_against_generation_params` to ensure "
                "the filename hash matches `eval_data_split.generation_hash(...)`."
            )

        ok, data = self._load_common(
            expected_hash=expected_hash,
            strict=strict,
            warn_if_validation_skipped=warn_msg,
            read_func=lambda: pickle.loads(self.file_path.read_bytes()),
        )
        if ok and data is not None:
            check_amazon_metadata(data, source=self.file_path)
            if expected_hash is not None and eval_points_metadata(data) is not None:
                self._validate_embedded_hash(data, expected_hash)
            self.data = data
            self._logger.info(f"Loaded {len(self.data)} evaluation points")
        return ok

    def _validate_embedded_hash(self, data: Any, expected_hash: str) -> None:
        """Self-describing sets: the embedded generation hash must equal the expected one.

        This check is always strict (it raises on a mismatch, also when ``load`` is called with ``strict=False``):
        a set must never be scored under another set's parameters.
        """
        meta = eval_points_metadata(data)
        assert meta is not None
        if meta["generation_hash"] != expected_hash:
            raise ValueError(
                f"Embedded generation hash {meta['generation_hash']!r} of '{self.file_path.name}' (candidate set "
                f"{meta.get('candidate_set')!r}) != expected hash {expected_hash!r}: the job's data_* params do not "
                f"describe this set (its own params: {meta.get('generation_params')})"
            )
        self._logger.info(f"Embedded-hash validation passed for '{self.file_path.name}' (hash='{expected_hash}')")

    def save(self, eval_points: list[Any], *, overwrite: bool = True):
        """Save evaluation points to pickle file.

        Parameters
        ----------
        eval_points : list[Any]
            List of evaluation points to serialize (any serializable eval point objects)
        overwrite : bool, optional
            True (default): write the file, replacing an existing one. False: refuse an existing file
            (``FileExistsError``) and write through ``<name>.partial`` plus a rename, so an interrupted job never
            leaves a truncated pickle under the final name.

        Creates parent directories if they don't exist.
        """
        self._ensure_parent_dir()

        self.data = eval_points
        if overwrite:
            self.file_path.write_bytes(pickle.dumps(self.data))
        else:
            if self.file_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing eval points {self.file_path}")
            partial = self.file_path.with_name(self.file_path.name + ".partial")
            with open(partial, "xb") as fh:
                fh.write(pickle.dumps(self.data))
                fh.flush()
                os.fsync(fh.fileno())
            if self.file_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing eval points {self.file_path} "
                                      f"(written meanwhile; this job's copy is {partial})")
            os.rename(partial, self.file_path)
        self._logger.info(f"Saved {len(eval_points)} evaluation points to `{self.file_path.as_posix()}`")
