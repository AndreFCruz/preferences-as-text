"""Tests for prediction checkpointing (scripts/utils/predictions_checkpoint.py)."""
from __future__ import annotations

import csv
import json
from unittest.mock import MagicMock, patch

import numpy as np

from utils.predictions_checkpoint import (
    CHECKPOINT_FIELDNAMES,
    PredictionsCheckpointPaths,
    PredictionsCheckpointWriter,
    _reconstruct_predictions_from_checkpoint,
    _truncate_partial_users,
    build_run_details,
    compute_run_hash,
    profile_text_hash,
    run_checkpointed_llm_predictions,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_eval_point(user_id: str, item_ids: list[str], labels: list[int]):
    """Create a minimal mock UserInteractionsEvalPoint."""
    items = []
    for iid in item_ids:
        item = MagicMock()
        item.get_item_id.return_value = iid
        item.item_id = iid
        items.append(item)

    user = MagicMock()
    user.get_user_id.return_value = user_id
    user.user_type = MagicMock()
    user.text_profile = "mock profile"

    pt = MagicMock()
    pt.user_profile = user
    pt.items = items
    pt.labels = labels
    pt.hash.return_value = f"hash_{user_id}"

    # construct_item_wise_eval_points returns per-item eval points
    def _construct():
        item_pts = []
        for item_obj, label in zip(items, labels):
            ipt = MagicMock()
            ipt.item = item_obj
            ipt.label = label
            item_pts.append(ipt)
        return item_pts

    pt.construct_item_wise_eval_points.side_effect = _construct
    return pt


def _make_classifier(model_name: str = "test/model"):
    """Create a minimal mock LLMClassifier."""
    clf = MagicMock()
    clf.details = {
        "class_name": "TestClassifier",
        "model_name": model_name,
        "seed": 42,
    }
    return clf


# ---------------------------------------------------------------------------
# Tests: compute_run_hash
# ---------------------------------------------------------------------------

class TestComputeRunHash:
    def test_deterministic(self):
        d = {"a": 1, "b": [2, 3]}
        assert compute_run_hash(d) == compute_run_hash(d)

    def test_different_inputs_different_hash(self):
        assert compute_run_hash({"a": 1}) != compute_run_hash({"a": 2})

    def test_length(self):
        h = compute_run_hash({"x": 1}, length=8)
        assert len(h) == 8

    def test_key_order_irrelevant(self):
        assert compute_run_hash({"a": 1, "b": 2}) == compute_run_hash({"b": 2, "a": 1})


# ---------------------------------------------------------------------------
# Tests: PredictionsCheckpointWriter
# ---------------------------------------------------------------------------

class TestCheckpointWriter:
    def test_append_and_load(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="test123", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        rows = [
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
            {"user_id": "u1", "item_id": "i2", "user_idx": 0, "item_idx": 1,
             "label": 0.0, "prob_neg": 0.6, "prob_pos": 0.4},
        ]
        writer.append_rows(rows)

        done = writer.load_done_keys_by_user()
        assert "u1" in done
        assert done["u1"] == {"i1", "i2"}

    def test_append_multiple_batches(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="test456", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
        ])
        writer.append_rows([
            {"user_id": "u2", "item_id": "i2", "user_idx": 1, "item_idx": 0,
             "label": 0.0, "prob_neg": 0.5, "prob_pos": 0.5},
        ])

        done = writer.load_done_keys_by_user()
        assert len(done) == 2
        assert "u1" in done and "u2" in done

    def test_write_state_atomic(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="test789", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        writer.write_state({"completed_users": 5, "total_users": 10})
        state = json.loads(paths.state_path.read_text())
        assert state["completed_users"] == 5

    def test_empty_csv_returns_empty_done_keys(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="empty", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)
        assert writer.load_done_keys_by_user() == {}


# ---------------------------------------------------------------------------
# Tests: _truncate_partial_users
# ---------------------------------------------------------------------------

class TestTruncatePartialUsers:
    def test_no_checkpoint_returns_empty(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="trunc1", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        eval_points = [_make_eval_point("u1", ["i1", "i2"], [1, 0])]
        done = _truncate_partial_users(writer, eval_points)
        assert done == {}

    def test_complete_user_kept(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="trunc2", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
            {"user_id": "u1", "item_id": "i2", "user_idx": 0, "item_idx": 1,
             "label": 0.0, "prob_neg": 0.6, "prob_pos": 0.4},
        ])

        eval_points = [_make_eval_point("u1", ["i1", "i2"], [1, 0])]
        done = _truncate_partial_users(writer, eval_points)
        assert "u1" in done
        assert done["u1"] == {"i1", "i2"}

    def test_partial_user_discarded(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="trunc3", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        # Only 1 of 2 items for u1
        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
        ])

        eval_points = [_make_eval_point("u1", ["i1", "i2"], [1, 0])]
        done = _truncate_partial_users(writer, eval_points)
        assert "u1" not in done

        # CSV should be rewritten without the partial rows
        reloaded = writer.load_done_keys_by_user()
        assert "u1" not in reloaded

    def test_mixed_complete_and_partial(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="trunc4", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        # u1 complete (2/2 items), u2 partial (1/2 items)
        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
            {"user_id": "u1", "item_id": "i2", "user_idx": 0, "item_idx": 1,
             "label": 0.0, "prob_neg": 0.6, "prob_pos": 0.4},
            {"user_id": "u2", "item_id": "i3", "user_idx": 1, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.2, "prob_pos": 0.8},
        ])

        eval_points = [
            _make_eval_point("u1", ["i1", "i2"], [1, 0]),
            _make_eval_point("u2", ["i3", "i4"], [1, 0]),
        ]
        done = _truncate_partial_users(writer, eval_points)
        assert "u1" in done
        assert "u2" not in done

        # CSV should only contain u1's rows
        with paths.predictions_csv_path.open() as f:
            rows = list(csv.DictReader(f))
        assert all(r["user_id"] == "u1" for r in rows)
        assert len(rows) == 2


# ---------------------------------------------------------------------------
# Tests: _reconstruct_predictions_from_checkpoint
# ---------------------------------------------------------------------------

class TestReconstructPredictions:
    def test_single_user(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="recon1", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
            {"user_id": "u1", "item_id": "i2", "user_idx": 0, "item_idx": 1,
             "label": 0.0, "prob_neg": 0.6, "prob_pos": 0.4},
        ])

        preds = _reconstruct_predictions_from_checkpoint(writer, n_users=1)
        assert len(preds) == 1
        np.testing.assert_allclose(preds[0], [[0.3, 0.7], [0.6, 0.4]], atol=1e-6)

    def test_multiple_users_correct_order(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="recon2", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        # Write user 1 then user 0 (out of order in CSV)
        writer.append_rows([
            {"user_id": "u2", "item_id": "i3", "user_idx": 1, "item_idx": 0,
             "label": 0.0, "prob_neg": 0.9, "prob_pos": 0.1},
        ])
        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 1,
             "label": 0.0, "prob_neg": 0.6, "prob_pos": 0.4},
            {"user_id": "u1", "item_id": "i2", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
        ])

        preds = _reconstruct_predictions_from_checkpoint(writer, n_users=2)
        assert len(preds) == 2
        # user 0 items sorted by item_idx: idx=0 first, idx=1 second
        np.testing.assert_allclose(preds[0], [[0.3, 0.7], [0.6, 0.4]], atol=1e-6)
        np.testing.assert_allclose(preds[1], [[0.9, 0.1]], atol=1e-6)


# ---------------------------------------------------------------------------
# Tests: run_checkpointed_llm_predictions (integration)
# ---------------------------------------------------------------------------

class TestRunCheckpointedLLMPredictions:
    def test_fresh_run(self, tmp_path):
        """All users predicted from scratch, checkpoint written."""
        clf = _make_classifier()
        # predict_proba returns shape (n_items, 2)
        clf.predict_proba.side_effect = [
            np.array([[0.3, 0.7], [0.6, 0.4]], dtype=np.float32),
            np.array([[0.1, 0.9]], dtype=np.float32),
        ]

        eval_points = [
            _make_eval_point("u1", ["i1", "i2"], [1, 0]),
            _make_eval_point("u2", ["i3"], [1]),
        ]

        with patch(
            "utils.predictions_checkpoint.default_cache_root",
            return_value=tmp_path,
        ):
            preds = run_checkpointed_llm_predictions(
                classifier=clf,
                eval_points=eval_points,
            )

        assert len(preds) == 2
        np.testing.assert_allclose(preds[0], [[0.3, 0.7], [0.6, 0.4]], atol=1e-6)
        np.testing.assert_allclose(preds[1], [[0.1, 0.9]], atol=1e-6)

        # Classifier called once per user
        assert clf.predict_proba.call_count == 2

    def test_resume_skips_completed_users(self, tmp_path):
        """Pre-populate checkpoint for user 0, verify it's skipped."""
        clf = _make_classifier()
        eval_points = [
            _make_eval_point("u1", ["i1", "i2"], [1, 0]),
            _make_eval_point("u2", ["i3"], [1]),
        ]

        # Pre-populate checkpoint for u1
        run_details = build_run_details(classifier=clf, eval_points=eval_points)
        run_hash = compute_run_hash(run_details)
        paths = PredictionsCheckpointPaths(run_hash=run_hash, root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)
        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
            {"user_id": "u1", "item_id": "i2", "user_idx": 0, "item_idx": 1,
             "label": 0.0, "prob_neg": 0.6, "prob_pos": 0.4},
        ])

        # Only user 2 should be predicted
        clf.predict_proba.return_value = np.array([[0.1, 0.9]], dtype=np.float32)

        with patch(
            "utils.predictions_checkpoint.default_cache_root",
            return_value=tmp_path,
        ):
            preds = run_checkpointed_llm_predictions(
                classifier=clf,
                eval_points=eval_points,
            )

        assert len(preds) == 2
        # u1 loaded from checkpoint
        np.testing.assert_allclose(preds[0], [[0.3, 0.7], [0.6, 0.4]], atol=1e-6)
        # u2 predicted fresh
        np.testing.assert_allclose(preds[1], [[0.1, 0.9]], atol=1e-6)
        # Classifier called only once (for u2)
        assert clf.predict_proba.call_count == 1

    def test_partial_user_re_predicted(self, tmp_path):
        """Partial checkpoint for a user should be discarded and re-predicted."""
        clf = _make_classifier()
        eval_points = [
            _make_eval_point("u1", ["i1", "i2"], [1, 0]),
        ]

        # Pre-populate PARTIAL checkpoint (only 1 of 2 items)
        run_details = build_run_details(classifier=clf, eval_points=eval_points)
        run_hash = compute_run_hash(run_details)
        paths = PredictionsCheckpointPaths(run_hash=run_hash, root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)
        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.99, "prob_pos": 0.01},
        ])

        # Fresh prediction should replace the partial data
        clf.predict_proba.return_value = np.array(
            [[0.3, 0.7], [0.6, 0.4]], dtype=np.float32
        )

        with patch(
            "utils.predictions_checkpoint.default_cache_root",
            return_value=tmp_path,
        ):
            preds = run_checkpointed_llm_predictions(
                classifier=clf,
                eval_points=eval_points,
            )

        assert clf.predict_proba.call_count == 1
        np.testing.assert_allclose(preds[0], [[0.3, 0.7], [0.6, 0.4]], atol=1e-6)

    def test_1d_predictions_expanded(self, tmp_path):
        """predict_proba returning 1D array (P(pos) only) is expanded to 2 cols."""
        clf = _make_classifier()
        # Return 1D: just P(positive) per item
        clf.predict_proba.return_value = np.array([0.7, 0.4], dtype=np.float32)

        eval_points = [
            _make_eval_point("u1", ["i1", "i2"], [1, 0]),
        ]

        with patch(
            "utils.predictions_checkpoint.default_cache_root",
            return_value=tmp_path,
        ):
            preds = run_checkpointed_llm_predictions(
                classifier=clf,
                eval_points=eval_points,
            )

        assert len(preds) == 1
        # 1D [0.7, 0.4] expanded to [[0.3, 0.7], [0.6, 0.4]]
        np.testing.assert_allclose(preds[0], [[0.3, 0.7], [0.6, 0.4]], atol=1e-6)


class TestReconstructCorruptCSV:
    """Test that corrupt CSV rows are skipped during reconstruction."""

    def test_corrupt_row_skipped(self, tmp_path):
        paths = PredictionsCheckpointPaths(run_hash="corrupt1", root_dir=tmp_path)
        writer = PredictionsCheckpointWriter(paths=paths, fieldnames=CHECKPOINT_FIELDNAMES)

        # Write valid rows
        writer.append_rows([
            {"user_id": "u1", "item_id": "i1", "user_idx": 0, "item_idx": 0,
             "label": 1.0, "prob_neg": 0.3, "prob_pos": 0.7},
        ])

        # Manually append a corrupt row (non-numeric prob_pos)
        with paths.predictions_csv_path.open("a", encoding="utf-8") as f:
            f.write("u1,i2,0,1,0.0,0.6,NOT_A_NUMBER\n")

        # Append another valid row after the corrupt one
        with paths.predictions_csv_path.open("a", encoding="utf-8") as f:
            f.write("u1,i3,0,2,1.0,0.2,0.8\n")

        preds = _reconstruct_predictions_from_checkpoint(writer, n_users=1)
        assert len(preds) == 1
        # Only 2 valid rows (item_idx 0 and 2), corrupt row skipped
        assert preds[0].shape == (2, 2)
        np.testing.assert_allclose(preds[0][0], [0.3, 0.7], atol=1e-6)
        np.testing.assert_allclose(preds[0][1], [0.2, 0.8], atol=1e-6)


class TestRunDetailsCoverProfileText:
    """Regenerated profiles must not resume from a checkpoint written with the old profile text."""

    def test_profile_text_hash(self):
        pt = _make_eval_point("u1", ["i1"], [1])
        h = profile_text_hash(pt)
        assert isinstance(h, str) and len(h) == 16
        pt.user_profile.text_profile = "a different profile"
        assert profile_text_hash(pt) != h
        pt.user_profile.text_profile = None
        assert profile_text_hash(pt) is None

    def test_run_hash_changes_with_profile_text(self):
        clf = _make_classifier()
        eval_points = [_make_eval_point("u1", ["i1", "i2"], [1, 0])]
        h_old = compute_run_hash(build_run_details(classifier=clf, eval_points=eval_points))
        eval_points[0].user_profile.text_profile = "regenerated profile, same user and candidates"
        h_new = compute_run_hash(build_run_details(classifier=clf, eval_points=eval_points))
        assert h_old != h_new

    def test_regenerated_profile_is_re_predicted(self, tmp_path):
        clf = _make_classifier()
        eval_points = [_make_eval_point("u1", ["i1", "i2"], [1, 0])]
        clf.predict_proba.return_value = np.array([[0.3, 0.7], [0.6, 0.4]], dtype=np.float32)
        with patch("utils.predictions_checkpoint.default_cache_root", return_value=tmp_path):
            run_checkpointed_llm_predictions(classifier=clf, eval_points=eval_points)
        assert clf.predict_proba.call_count == 1

        # Same user, same candidates, new profile text -> must call the model again, not reuse the checkpoint.
        eval_points[0].user_profile.text_profile = "regenerated profile"
        clf.predict_proba.return_value = np.array([[0.2, 0.8], [0.5, 0.5]], dtype=np.float32)
        with patch("utils.predictions_checkpoint.default_cache_root", return_value=tmp_path):
            preds = run_checkpointed_llm_predictions(classifier=clf, eval_points=eval_points)
        assert clf.predict_proba.call_count == 2
        np.testing.assert_allclose(preds[0], [[0.2, 0.8], [0.5, 0.5]], atol=1e-6)


class TestRunDetailsCoverAmazonItemText:
    """A run must not resume a run whose Amazon item text rendered differently."""

    @staticmethod
    def _amazon_eval_point(description: list[str]):
        from datetime import datetime

        from llms_for_md.amazon_data.schema import AmazonProduct, AmazonReview
        from llms_for_md.amazon_data.user import AmazonUser
        from llms_for_md.eval_data import UserInteractionsEvalPoint
        from llms_for_md.generic_data import UserType

        liked = AmazonProduct(parent_asin="B000", title="Earlier Album", main_category="Digital Music")
        review = AmazonReview(review_id="u1_B000", user_id="u1", parent_asin="B000", rating=5.0,
                              text="Wonderful record.", timestamp=datetime(2023, 1, 1))
        user = AmazonUser([review], [liked], user_type=UserType.PROFILE)
        user.set_text_profile("Likes soul records.", interactions_used_for_text_profile=["u1_B000"], tags=["soul"])
        items = [
            AmazonProduct(parent_asin="B001", title="Album One", main_category="Digital Music",
                          categories=["CDs & Vinyl"], description=description),
            AmazonProduct(parent_asin="B002", title="Album Two", main_category="Digital Music"),
        ]
        return UserInteractionsEvalPoint(
            user_profile=user, items=items, labels=[1, 0],
            prompting_params={"prompt_style": "product", "item_max_reviews": 0},
        )

    def test_prompt_hashes_only_for_amazon(self):
        clf = _make_classifier()
        amazon = build_run_details(classifier=clf, eval_points=[self._amazon_eval_point(["A fine album."])])
        assert len(amazon["prompt_hashes"]) == 1
        other = build_run_details(classifier=clf, eval_points=[_make_eval_point("u1", ["i1"], [1])])
        assert "prompt_hashes" not in other

    def test_run_hash_changes_with_item_description(self):
        clf = _make_classifier()
        clean = self._amazon_eval_point(["A fine album."])
        char_split = self._amazon_eval_point(list('["A fine album."]'))
        # Same user, candidates, labels and profile text.
        assert clean.hash() == char_split.hash()
        assert profile_text_hash(clean) == profile_text_hash(char_split)
        h_clean = compute_run_hash(build_run_details(classifier=clf, eval_points=[clean]))
        h_char_split = compute_run_hash(build_run_details(classifier=clf, eval_points=[char_split]))
        assert h_clean != h_char_split
        assert h_clean == compute_run_hash(
            build_run_details(classifier=clf, eval_points=[self._amazon_eval_point(["A fine album."])])
        )

    def test_frozen_run_hash_for_other_datasets(self):
        """Run hashes of other datasets hold no prompt hashes."""
        clf = _make_classifier()
        eval_points = [_make_eval_point("u1", ["i1", "i2"], [1, 0]), _make_eval_point("u2", ["i3"], [1])]
        details = build_run_details(classifier=clf, eval_points=eval_points)
        assert sorted(details) == ["classifier", "n_users", "profile_text_hashes", "user_hashes"]
        assert compute_run_hash(details) == "61572918e4d4e134"
