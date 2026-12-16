"""Tests for hash validation in serialized profile classes.

These tests verify that:
1. Hash can be extracted from standardized filenames
2. Hash validation works correctly when loading files
3. Warnings/errors are raised appropriately on hash mismatch
"""

import json
import pickle
import pytest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

import sys
import logging

# Add scripts directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from utils.serialized_user_profiles import SerializedUserProfiles  # noqa: E402
from utils.serialized_eval_points import SerializedEvalPoints  # noqa: E402


def make_mock_eval_data_split(
    split_hash_value: str,
    *,
    generation_hash_value: str | None = None,
) -> MagicMock:
    """Create a mock EvalDataSplit that returns the specified hashes."""
    mock = MagicMock()
    mock.hash.return_value = split_hash_value
    if generation_hash_value is not None:
        mock.generation_hash.return_value = generation_hash_value
    return mock


class TestSerializedUserProfilesHashExtraction:
    """Tests for hash extraction from user profiles filenames."""

    def test_extract_hash_from_standard_filename(self):
        """Can extract hash from standardized filename."""
        path = Path("user_profiles_goodreads_gpt_4_test_abc12345.json")
        extracted = SerializedUserProfiles.extract_hash_from_filename(path)
        assert extracted == "abc12345"

    def test_extract_hash_longer_hash(self):
        """Can extract longer hashes."""
        path = Path("user_profiles_goodreads_gpt_4_test_abc123456789abcd.json")
        extracted = SerializedUserProfiles.extract_hash_from_filename(path)
        assert extracted == "abc123456789abcd"

    def test_extract_hash_returns_none_for_nonstandard_filename(self):
        """Returns None for non-standard filenames."""
        path = Path("some_random_file.json")
        extracted = SerializedUserProfiles.extract_hash_from_filename(path)
        assert extracted is None

    def test_extract_hash_returns_none_for_no_extension(self):
        """Returns None for files without .json extension."""
        path = Path("user_profiles_goodreads_gpt_4_test_abc12345")
        extracted = SerializedUserProfiles.extract_hash_from_filename(path)
        assert extracted is None


class TestSerializedUserProfilesHashValidation:
    """Tests for hash validation when loading user profiles."""

    def test_load_without_validation_logs_warning(self, caplog):
        """Loading without eval_data_split logs a warning about skipped validation."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "user_profiles_goodreads_gpt_4_test_abc12345.json"
            path.write_text(json.dumps({"user_1": {"text_profile": "test"}}))

            profiles = SerializedUserProfiles(path)

            with caplog.at_level(logging.WARNING):
                result = profiles.load()

            assert result is True
            assert "user_1" in profiles.data
            assert "without validation" in caplog.text

    def test_load_with_matching_hash_succeeds(self):
        """Loading with matching eval_data_split hash succeeds without warnings."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "user_profiles_goodreads_gpt_4_test_abc12345.json"
            path.write_text(json.dumps({"user_1": {"text_profile": "test"}}))

            profiles = SerializedUserProfiles(path)
            mock_split = make_mock_eval_data_split("abc12345")

            result = profiles.load(validate_against_eval_data_split=mock_split)
            assert result is True
            mock_split.hash.assert_called_once()

    def test_load_with_mismatched_hash_warns(self, caplog):
        """Loading with mismatched hash logs an error by default."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "user_profiles_goodreads_gpt_4_test_abc12345.json"
            path.write_text(json.dumps({"user_1": {"text_profile": "test"}}))

            profiles = SerializedUserProfiles(path)
            mock_split = make_mock_eval_data_split("different_hash")

            with caplog.at_level(logging.ERROR):
                result = profiles.load(validate_against_eval_data_split=mock_split)

            assert result is True  # Still loads
            assert "mismatch" in caplog.text.lower()

    def test_load_with_mismatched_hash_strict_raises(self):
        """Loading with mismatched hash raises ValueError when strict."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "user_profiles_goodreads_gpt_4_test_abc12345.json"
            path.write_text(json.dumps({"user_1": {"text_profile": "test"}}))

            profiles = SerializedUserProfiles(path)
            mock_split = make_mock_eval_data_split("different_hash")

            with pytest.raises(ValueError, match="mismatch"):
                profiles.load(validate_against_eval_data_split=mock_split, strict=True)

    def test_load_nonstandard_filename_with_expected_hash_warns(self, caplog):
        """Loading non-standard filename with expected_hash logs warning."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "custom_profiles.json"
            path.write_text(json.dumps({"user_1": {"text_profile": "test"}}))

            profiles = SerializedUserProfiles(path)
            mock_split = make_mock_eval_data_split("abc12345")

            with caplog.at_level(logging.WARNING):
                result = profiles.load(validate_against_eval_data_split=mock_split)

            assert result is True
            assert "Cannot validate hash" in caplog.text


class TestSerializedEvalPointsHashExtraction:
    """Tests for hash extraction from eval points filenames."""

    def test_extract_hash_from_standard_filename(self):
        """Can extract hash from standardized filename."""
        path = Path("eval-points_goodreads_gpt_4_test_seed-42_n-users-100_abc12345.pkl")
        extracted = SerializedEvalPoints.extract_hash_from_filename(path)
        assert extracted == "abc12345"

    def test_extract_hash_returns_none_for_nonstandard_filename(self):
        """Returns None for non-standard filenames."""
        path = Path("eval_points.pkl")
        extracted = SerializedEvalPoints.extract_hash_from_filename(path)
        assert extracted is None


class TestSerializedEvalPointsHashValidation:
    """Tests for hash validation when loading eval points."""

    def test_load_without_validation_logs_warning(self, caplog):
        """Loading without eval_data_split logs a warning about skipped validation."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "eval-points_goodreads_gpt_4_test_seed-42_n-users-100_abc12345.pkl"
            with open(path, "wb") as f:
                pickle.dump([{"user_id": "user_1"}], f)

            eval_points = SerializedEvalPoints(path)

            with caplog.at_level(logging.WARNING):
                result = eval_points.load()

            assert result is True
            assert "without validation" in caplog.text

    def test_load_with_matching_hash_succeeds(self):
        """Loading with matching eval_data_split hash succeeds without warnings."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "eval-points_goodreads_gpt_4_test_seed-42_n-users-100_abc12345.pkl"
            with open(path, "wb") as f:
                pickle.dump([{"user_id": "user_1"}], f)

            eval_points = SerializedEvalPoints(path)
            mock_split = make_mock_eval_data_split("splithash", generation_hash_value="abc12345")

            result = eval_points.load(
                validate_against_eval_data_split=mock_split,
                validate_against_generation_params={"eval_split": "test"},
            )

            assert result is True

    def test_load_with_mismatched_hash_warns(self, caplog):
        """Loading with mismatched hash logs an error by default."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "eval-points_goodreads_gpt_4_test_seed-42_n-users-100_abc12345.pkl"
            with open(path, "wb") as f:
                pickle.dump([{"user_id": "user_1"}], f)

            eval_points = SerializedEvalPoints(path)
            mock_split = make_mock_eval_data_split("splithash", generation_hash_value="different_hash")

            with caplog.at_level(logging.ERROR):
                result = eval_points.load(
                    validate_against_eval_data_split=mock_split,
                    validate_against_generation_params={"eval_split": "test"},
                )

            assert result is True
            assert "mismatch" in caplog.text.lower()

    def test_load_with_mismatched_hash_strict_raises(self):
        """Loading with mismatched hash raises ValueError when strict."""
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "eval-points_goodreads_gpt_4_test_seed-42_n-users-100_abc12345.pkl"
            with open(path, "wb") as f:
                pickle.dump([{"user_id": "user_1"}], f)

            eval_points = SerializedEvalPoints(path)
            mock_split = make_mock_eval_data_split("splithash", generation_hash_value="different_hash")

            with pytest.raises(ValueError, match="mismatch"):
                eval_points.load(
                    validate_against_eval_data_split=mock_split,
                    validate_against_generation_params={"eval_split": "test"},
                    strict=True,
                )
