"""Tests for SupervisedTabularClassifier."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llms_for_md.classifiers.supervised_tabular import SupervisedTabularClassifier, _TORCH_AVAILABLE

_skip_no_torch = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
from llms_for_md.generic_data.user import BaseUser, UserType


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


@dataclass
class DummyItem:
    item_id: str

    def get_item_id(self) -> str:
        return self.item_id

    def describe(self, **kwargs: Any) -> str:
        return f"Item {self.item_id}"


class DummyUser(BaseUser):
    def __init__(self, user_id: str, user_type: UserType = UserType.PROFILE):
        super().__init__(user_type=user_type)
        self._user_id = user_id

    def get_user_id(self) -> str:
        return self._user_id

    def get_interactions_sorted(self) -> list:
        return []

    def get_items(self) -> list:
        return []

    def describe(self, **kwargs) -> str:
        return f"User {self._user_id}"

    def split_interactions_on_date(self, date, **kwargs):
        return [], []


@dataclass(frozen=True, kw_only=True)
class FakeUserInteractionsEvalPoint:
    """Minimal stand-in for UserInteractionsEvalPoint for testing."""
    user_profile: DummyUser
    items: list[DummyItem]
    labels: list[int]


def _make_classifier(
    *,
    item_to_tags: dict[str, list[str]] | None = None,
    user_to_tags: dict[str, list[str]] | None = None,
    tag_to_cluster: dict[str, int] | None = None,
    train_eval_points_path: Path | None = None,
    scoring_function: str = "diagonal",
    **kwargs,
) -> SupervisedTabularClassifier:
    if item_to_tags is None:
        item_to_tags = {
            "item_A": ["fantasy", "adventure"],
            "item_B": ["mystery", "thriller"],
            "item_C": ["fantasy", "mystery"],
            "item_D": ["romance"],
        }
    if user_to_tags is None:
        user_to_tags = {
            "user_1": ["fantasy", "adventure"],
            "user_2": ["mystery", "thriller"],
            "user_3": ["romance", "adventure"],
        }
    return SupervisedTabularClassifier(
        item_to_tags=item_to_tags,
        user_to_tags=user_to_tags,
        tag_to_cluster=tag_to_cluster,
        train_eval_points_path=train_eval_points_path,
        scoring_function=scoring_function,
        **kwargs,
    )


def _make_train_eval_points() -> list[FakeUserInteractionsEvalPoint]:
    """Create synthetic eval points for training."""
    return [
        FakeUserInteractionsEvalPoint(
            user_profile=DummyUser("user_1", UserType.PROFILE),
            items=[
                DummyItem("item_A"),  # fantasy+adventure user likes fantasy+adventure
                DummyItem("item_B"),  # mystery+thriller user does NOT like
                DummyItem("item_C"),  # fantasy+mystery partially matches
                DummyItem("item_D"),  # romance no overlap
            ],
            labels=[1, 0, 1, 0],
        ),
        FakeUserInteractionsEvalPoint(
            user_profile=DummyUser("user_2", UserType.PROFILE),
            items=[
                DummyItem("item_A"),
                DummyItem("item_B"),
                DummyItem("item_C"),
                DummyItem("item_D"),
            ],
            labels=[0, 1, 1, 0],
        ),
        FakeUserInteractionsEvalPoint(
            user_profile=DummyUser("user_3", UserType.PROFILE),
            items=[
                DummyItem("item_A"),
                DummyItem("item_B"),
                DummyItem("item_C"),
                DummyItem("item_D"),
            ],
            labels=[1, 0, 0, 1],
        ),
    ]


def _save_eval_points(eval_points, tmp_path: Path) -> Path:
    """Pickle eval points to a temp file and return the path."""
    pkl_path = tmp_path / "train_eval_points.pkl"
    pkl_path.write_bytes(pickle.dumps(eval_points))
    return pkl_path


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


class TestExtractFeaturePairs:
    def test_shapes(self):
        clf = _make_classifier()
        eval_points = _make_train_eval_points()
        U, V, y = clf._extract_feature_pairs(eval_points)

        # 3 users * 4 items = 12 samples
        assert U.shape[0] == 12
        assert V.shape[0] == 12
        assert y.shape[0] == 12

        d = len(clf.feature_vocabulary)
        assert U.shape[1] == d
        assert V.shape[1] == d

    def test_labels_match(self):
        clf = _make_classifier()
        eval_points = _make_train_eval_points()
        _, _, y = clf._extract_feature_pairs(eval_points)

        np.testing.assert_array_equal(y[:4], [1, 0, 1, 0])
        np.testing.assert_array_equal(y[4:8], [0, 1, 1, 0])
        np.testing.assert_array_equal(y[8:], [1, 0, 0, 1])

    def test_user_features_correct(self):
        clf = _make_classifier()
        eval_points = _make_train_eval_points()
        U, _, _ = clf._extract_feature_pairs(eval_points)

        # First 4 rows should all be user_1's features (repeated for 4 items)
        np.testing.assert_array_equal(U[0], U[1])
        np.testing.assert_array_equal(U[0], U[2])
        np.testing.assert_array_equal(U[0], U[3])


class TestBuildScoringInput:
    def test_diagonal_input(self):
        clf = _make_classifier(scoring_function="diagonal")
        d = len(clf.feature_vocabulary)
        U = np.ones((3, d), dtype=np.float32)
        V = np.full((3, d), 2.0, dtype=np.float32)
        X = clf._build_scoring_input(U, V)
        assert X.shape == (3, d)
        np.testing.assert_array_equal(X, U * V)

    def test_interaction_mlp_input(self):
        clf = _make_classifier(scoring_function="interaction_mlp")
        d = len(clf.feature_vocabulary)
        U = np.ones((3, d), dtype=np.float32)
        V = np.full((3, d), 2.0, dtype=np.float32)
        X = clf._build_scoring_input(U, V)
        assert X.shape == (3, 2 * d)
        # First d columns = product, last d = |diff|
        np.testing.assert_array_equal(X[:, :d], U * V)
        np.testing.assert_array_equal(X[:, d:], np.abs(U - V))

    def test_bilinear_raises(self):
        clf = _make_classifier(scoring_function="bilinear")
        d = len(clf.feature_vocabulary)
        with pytest.raises(ValueError, match="not applicable"):
            clf._build_scoring_input(np.zeros((1, d)), np.zeros((1, d)))


# ---------------------------------------------------------------------------
# Diagonal scoring
# ---------------------------------------------------------------------------


class TestDiagonal:
    def test_fit_and_predict(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="diagonal",
        )
        clf.fit()

        assert clf._trained_model is not None
        assert clf._training_stats is not None
        assert clf._training_stats["scoring_function"] == "diagonal"
        assert clf._training_stats["n_samples"] == 12

    def test_coef_shape(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="diagonal",
        )
        clf.fit()

        d = len(clf.feature_vocabulary)
        assert clf._trained_model.coef_.shape == (1, d)

    def test_with_standardization(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="diagonal",
            standardize_features=True,
        )
        clf.fit()
        assert clf._scaler is not None
        assert clf._trained_model is not None


# ---------------------------------------------------------------------------
# Bilinear scoring
# ---------------------------------------------------------------------------


@_skip_no_torch
class TestBilinear:
    def test_fit_full_rank(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
        )
        clf.fit()

        d = len(clf.feature_vocabulary)
        assert clf._W is not None
        assert clf._W.shape == (d, d)
        assert clf._training_stats["scoring_function"] == "bilinear"
        assert clf._training_stats["optimizer_converged"]

    def test_fit_low_rank(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            bilinear_rank=2,
        )
        clf.fit()

        d = len(clf.feature_vocabulary)
        assert clf._W.shape == (d, d)
        # Low-rank W = A^T A should be PSD
        eigenvalues = np.linalg.eigvalsh(clf._W)
        assert np.all(eigenvalues >= -1e-6)

    def test_low_rank_W_has_correct_rank(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        rank = 2
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            bilinear_rank=rank,
        )
        clf.fit()

        # W = A^T A where A is (rank, d), so rank(W) <= rank
        effective_rank = np.linalg.matrix_rank(clf._W, tol=1e-4)
        assert effective_rank <= rank

    def test_loss_decreases_full_rank(self, tmp_path):
        """Training loss must decrease over epochs (full-rank)."""
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            regularization_C=1.0,
            max_iter=80,
        )
        clf.fit()

        losses = clf._training_stats["epoch_losses"]
        assert len(losses) == 80
        # First epoch loss > last epoch loss
        assert losses[0] > losses[-1], (
            f"Loss did not decrease: first={losses[0]:.6f}, last={losses[-1]:.6f}"
        )
        # Average of first 5 epochs > average of last 5 epochs
        assert np.mean(losses[:5]) > np.mean(losses[-5:])

    def test_loss_decreases_low_rank(self, tmp_path):
        """Training loss must decrease over epochs (low-rank)."""
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            bilinear_rank=2,
            regularization_C=1.0,
            max_iter=80,
        )
        clf.fit()

        losses = clf._training_stats["epoch_losses"]
        assert len(losses) == 80
        assert losses[0] > losses[-1], (
            f"Loss did not decrease: first={losses[0]:.6f}, last={losses[-1]:.6f}"
        )
        assert np.mean(losses[:5]) > np.mean(losses[-5:])

    def test_predictions_in_valid_range(self, tmp_path):
        """Bilinear predictions must be in [0, 1]."""
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            max_iter=50,
        )
        clf.fit()

        test_points = [
            FakeUserInteractionsEvalPoint(
                user_profile=DummyUser("user_1", UserType.PROFILE),
                items=[DummyItem("item_A"), DummyItem("item_B"),
                       DummyItem("item_C"), DummyItem("item_D")],
                labels=[1, 0, 1, 0],
            ),
        ]
        preds = clf.predict_proba_user_interactions(test_points, show_pbar=False)
        assert np.all(preds[0] >= 0.0) and np.all(preds[0] <= 1.0)

    def test_custom_batch_size(self, tmp_path):
        """Training works with a custom batch size."""
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            bilinear_batch_size=4,
            max_iter=20,
        )
        clf.fit()

        assert clf._W is not None
        assert clf._training_stats["final_loss"] >= 0.0

    def test_training_stats_keys(self, tmp_path):
        """Training stats dict has all expected keys."""
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            max_iter=10,
        )
        clf.fit()

        expected_keys = {
            "scoring_function", "bilinear_rank", "n_samples",
            "n_features", "n_params", "n_positive", "n_negative",
            "train_accuracy", "optimizer_converged", "optimizer_message",
            "final_loss", "epoch_losses",
        }
        assert expected_keys == set(clf._training_stats.keys())


# ---------------------------------------------------------------------------
# Interaction MLP scoring
# ---------------------------------------------------------------------------


class TestInteractionMLP:
    def test_fit_and_predict(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="interaction_mlp",
            hidden_layer_sizes=(8,),
        )
        clf.fit()

        assert clf._trained_model is not None
        assert clf._training_stats["scoring_function"] == "interaction_mlp"

    def test_with_standardization(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="interaction_mlp",
            hidden_layer_sizes=(8,),
            standardize_features=True,
        )
        clf.fit()
        assert clf._scaler is not None


# ---------------------------------------------------------------------------
# Prediction interface (all scoring functions)
# ---------------------------------------------------------------------------


class TestPredictionInterface:
    @pytest.fixture(params=[
        "diagonal",
        pytest.param("bilinear", marks=_skip_no_torch),
        "interaction_mlp",
    ])
    def trained_clf(self, request, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        kwargs = {"scoring_function": request.param}
        if request.param == "interaction_mlp":
            kwargs["hidden_layer_sizes"] = (8,)
        clf = _make_classifier(train_eval_points_path=pkl_path, **kwargs)
        clf.fit()
        return clf

    def test_predict_item_interaction(self, trained_clf):
        from llms_for_md.eval_data import UserItemInteractionEvalPoint
        samples = [
            UserItemInteractionEvalPoint(
                user_profile=DummyUser("user_1", UserType.PROFILE),
                item=DummyItem("item_A"),
                label=1,
            ),
            UserItemInteractionEvalPoint(
                user_profile=DummyUser("user_1", UserType.PROFILE),
                item=DummyItem("item_B"),
                label=0,
            ),
        ]
        preds = trained_clf.predict_proba_item_interaction(samples)
        assert preds.shape == (2,)
        assert np.all((preds >= 0) & (preds <= 1))

    def test_predict_user_interactions(self, trained_clf):
        test_points = [
            FakeUserInteractionsEvalPoint(
                user_profile=DummyUser("user_1", UserType.PROFILE),
                items=[DummyItem("item_A"), DummyItem("item_B")],
                labels=[1, 0],
            ),
        ]
        preds = trained_clf.predict_proba_user_interactions(
            test_points, show_pbar=False
        )
        assert len(preds) == 1
        assert preds[0].shape == (2,)
        assert np.all((preds[0] >= 0) & (preds[0] <= 1))

# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_untrained_predict_raises(self):
        clf = _make_classifier()
        with pytest.raises(RuntimeError, match="must be fit"):
            clf.predict_proba_user_interactions_single_sample(
                FakeUserInteractionsEvalPoint(
                    user_profile=DummyUser("user_1", UserType.PROFILE),
                    items=[DummyItem("item_A")],
                    labels=[1],
                )
            )

    def test_fit_without_path_raises(self):
        clf = _make_classifier(train_eval_points_path=None)
        with pytest.raises(ValueError, match="requires train_eval_points_path"):
            clf.fit()

    def test_missing_user_returns_valid(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(train_eval_points_path=pkl_path)
        clf.fit()

        test_points = [
            FakeUserInteractionsEvalPoint(
                user_profile=DummyUser("unknown_user", UserType.PROFILE),
                items=[DummyItem("item_A")],
                labels=[0],
            ),
        ]
        preds = clf.predict_proba_user_interactions(test_points, show_pbar=False)
        assert len(preds) == 1
        assert np.all((preds[0] >= 0) & (preds[0] <= 1))

    def test_missing_item_returns_valid(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(train_eval_points_path=pkl_path)
        clf.fit()

        test_points = [
            FakeUserInteractionsEvalPoint(
                user_profile=DummyUser("user_1", UserType.PROFILE),
                items=[DummyItem("unknown_item")],
                labels=[0],
            ),
        ]
        preds = clf.predict_proba_user_interactions(test_points, show_pbar=False)
        assert len(preds) == 1
        assert np.all((preds[0] >= 0) & (preds[0] <= 1))

    def test_unknown_scoring_function_raises(self):
        clf = _make_classifier(scoring_function="diagonal")
        clf._scoring_function = "unknown"
        with pytest.raises(ValueError):
            clf.fit()


# ---------------------------------------------------------------------------
# Details property
# ---------------------------------------------------------------------------


class TestDetails:
    @_skip_no_torch
    def test_details_fields(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="bilinear",
            bilinear_rank=3,
        )
        details = clf.details

        assert details["scoring_function"] == "bilinear"
        assert details["bilinear_rank"] == 3
        assert details["is_trained"] is False

        clf.fit()
        details = clf.details
        assert details["is_trained"] is True
        assert details["training_stats"] is not None

    def test_details_no_old_fields(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(train_eval_points_path=pkl_path)
        details = clf.details

        # These old fields should not exist
        assert "model_type" not in details
        assert "feature_combination" not in details
        assert "append_interaction_features" not in details
        assert "xgb_max_depth" not in details


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


class TestNormalization:
    def test_normalize_features(self, tmp_path):
        eval_points = _make_train_eval_points()
        pkl_path = _save_eval_points(eval_points, tmp_path)
        clf = _make_classifier(
            train_eval_points_path=pkl_path,
            scoring_function="diagonal",
            normalize_features=True,
        )
        clf.fit()

        # Should produce valid predictions
        test_points = [
            FakeUserInteractionsEvalPoint(
                user_profile=DummyUser("user_1", UserType.PROFILE),
                items=[DummyItem("item_A"), DummyItem("item_B")],
                labels=[1, 0],
            ),
        ]
        preds = clf.predict_proba_user_interactions(test_points, show_pbar=False)
        assert np.all((preds[0] >= 0) & (preds[0] <= 1))

    def test_normalize_zero_vector(self):
        vec = np.zeros(5, dtype=np.float32)
        result = SupervisedTabularClassifier._normalize_vector(vec)
        np.testing.assert_array_equal(result, vec)
