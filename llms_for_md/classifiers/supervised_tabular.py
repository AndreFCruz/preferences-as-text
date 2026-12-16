import json
import pickle
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

try:
    import torch
    _TORCH_AVAILABLE = hasattr(torch, "from_numpy")
except ModuleNotFoundError:
    _TORCH_AVAILABLE = False

from .tabular import TabularClassifier
from ..generic_data.user import BaseUser
from ..eval_data import (
    UserInteractionsEvalPoint,
    UserItemInteractionEvalPoint,
)

_SCORING_FUNCTION_LITERAL = Literal[
    "diagonal", "bilinear", "interaction_mlp",
]


class SupervisedTabularClassifier(TabularClassifier):
    """A supervised tabular recommender that learns a scoring function
    over the shared user-item feature space.

    Users and items are embedded in the same tag/cluster feature space by
    the parent :class:`TabularClassifier`.  The unsupervised baseline
    scores pairs via ``u^T v`` (identity-weighted inner product).  This
    class learns a *better* scoring function from labeled data:

    * ``"diagonal"``: ``score = sigma(w^T (u * v) + b)`` — learns
      per-feature importance via logistic regression on the element-wise
      product.  d+1 parameters.
    * ``"bilinear"``: ``score = sigma(u^T W v + b)`` — learns all
      cross-feature interactions.  Optionally low-rank (W = A^T A).
    * ``"interaction_mlp"``: feeds ``[u * v; |u - v|]`` to a small MLP.

    Parameters
    ----------
    train_eval_points_path : Path or str, optional
        Pickle file with ``list[UserInteractionsEvalPoint]`` for training.
    scoring_function : {"diagonal", "bilinear", "interaction_mlp"}
        Which scoring model to use.  Default ``"diagonal"``.
    regularization_C : float
        Inverse regularization strength.  For diagonal this is the
        sklearn ``C`` parameter; for bilinear it controls the Frobenius
        penalty as ``lambda = 1/C``.  Default 1.0.
    bilinear_rank : int or None
        If set, constrain the bilinear W to low rank via W = A^T A
        where A is (rank x d).  None means full rank.  Only used when
        ``scoring_function="bilinear"``.
    class_weight : {"balanced"} or None
        Class weighting strategy for diagonal and interaction_mlp.
        ``"balanced"`` auto-adjusts for imbalanced labels.  Default
        ``"balanced"``.
    normalize_features : bool
        L2-normalize user and item vectors before scoring.  Default False.
    standardize_features : bool
        Fit a StandardScaler on training features (diagonal and
        interaction_mlp only).  Default False.
    hidden_layer_sizes : tuple[int, ...]
        Hidden layers for the interaction MLP.  Default ``(64,)``.
    learning_rate_init : float
        Initial learning rate for MLP.  Default 0.001.
    alpha : float
        L2 penalty for MLP.  Default 0.0001.
    max_iter : int or None
        Maximum iterations.  Defaults depend on scoring function.
    """

    @classmethod
    def construct_from_files(
        cls,
        *,
        item_to_tags_path: Path | None = None,
        book_to_tags_path: Path | None = None,
        user_to_tags_path: Path,
        tag_to_cluster_path: Path | None = None,
        feature_encoding: Literal["binary", "count"] = "binary",
        use_idf_weighting: bool = False,
        train_eval_points_path: Path | str | None = None,
        scoring_function: _SCORING_FUNCTION_LITERAL = "diagonal",
        regularization_C: float = 1.0,
        bilinear_rank: int | None = None,
        bilinear_batch_size: int = 4096,
        class_weight: str | None = "balanced",
        normalize_features: bool = False,
        standardize_features: bool = False,
        hidden_layer_sizes: tuple[int, ...] | list[int] = (64,),
        learning_rate_init: float = 0.001,
        alpha: float = 0.0001,
        max_iter: int | None = None,
        distance_metric: Literal["cosine", "euclidean", "dot_product"] = "dot_product",
        top_k: int = None,
        seed: int = 42,
    ) -> "SupervisedTabularClassifier":
        """Construct a SupervisedTabularClassifier from files."""
        if not ((item_to_tags_path is not None) ^ (book_to_tags_path is not None)):
            raise ValueError(
                f"Exactly one of item_to_tags_path or book_to_tags_path must be provided; "
                f"got {item_to_tags_path} and {book_to_tags_path}"
            )

        if item_to_tags_path is None:
            item_to_tags_path = book_to_tags_path

        print(f"Loading item-to-tags from {item_to_tags_path}")
        with open(item_to_tags_path, "r") as f:
            item_to_tags = json.load(f)

        print(f"Loading user-to-tags from {user_to_tags_path}")
        with open(user_to_tags_path, "r") as f:
            user_to_tags = json.load(f)

        tag_to_cluster = None
        if tag_to_cluster_path is not None:
            print(f"Loading tag-to-cluster from {tag_to_cluster_path}")
            with open(tag_to_cluster_path, "r") as f:
                tag_to_cluster = json.load(f)

        return cls(
            item_to_tags=item_to_tags,
            user_to_tags=user_to_tags,
            tag_to_cluster=tag_to_cluster,
            feature_encoding=feature_encoding,
            use_idf_weighting=use_idf_weighting,
            distance_metric=distance_metric,
            top_k=top_k,
            seed=seed,
            train_eval_points_path=train_eval_points_path,
            scoring_function=scoring_function,
            regularization_C=regularization_C,
            bilinear_rank=bilinear_rank,
            bilinear_batch_size=bilinear_batch_size,
            class_weight=class_weight,
            normalize_features=normalize_features,
            standardize_features=standardize_features,
            hidden_layer_sizes=hidden_layer_sizes,
            learning_rate_init=learning_rate_init,
            alpha=alpha,
            max_iter=max_iter,
        )

    def __init__(
        self,
        *,
        item_to_tags: dict[str, list[str]] | None = None,
        book_to_tags: dict[str, list[str]] | None = None,
        user_to_tags: dict[str, list[str]],
        tag_to_cluster: dict[str, int] | None = None,
        feature_encoding: Literal["binary", "count"] = "binary",
        use_idf_weighting: bool = False,
        distance_metric: Literal["cosine", "euclidean", "dot_product"] = "dot_product",
        top_k: int = None,
        seed: int = 42,
        train_eval_points_path: Path | str | None = None,
        scoring_function: _SCORING_FUNCTION_LITERAL = "diagonal",
        regularization_C: float = 1.0,
        bilinear_rank: int | None = None,
        bilinear_batch_size: int = 4096,
        class_weight: str | None = "balanced",
        normalize_features: bool = False,
        standardize_features: bool = False,
        hidden_layer_sizes: tuple[int, ...] | list[int] = (64,),
        learning_rate_init: float = 0.001,
        alpha: float = 0.0001,
        max_iter: int | None = None,
    ):
        super().__init__(
            item_to_tags=item_to_tags,
            book_to_tags=book_to_tags,
            user_to_tags=user_to_tags,
            tag_to_cluster=tag_to_cluster,
            feature_encoding=feature_encoding,
            use_idf_weighting=use_idf_weighting,
            distance_metric=distance_metric,
            top_k=top_k,
            seed=seed,
        )

        self._train_eval_points_path = (
            Path(train_eval_points_path) if train_eval_points_path else None
        )
        self._scoring_function = scoring_function
        self._regularization_C = regularization_C
        self._bilinear_rank = bilinear_rank
        self._bilinear_batch_size = bilinear_batch_size
        self._class_weight = class_weight
        self._normalize_features = normalize_features
        self._standardize_features = standardize_features
        self._hidden_layer_sizes = tuple(hidden_layer_sizes)
        self._learning_rate_init = learning_rate_init
        self._alpha = alpha
        self._max_iter = max_iter

        # Trained state
        self._trained_model = None  # sklearn model (diagonal / interaction_mlp)
        self._W: np.ndarray | None = None  # bilinear weight matrix (d, d)
        self._b: float = 0.0  # bilinear bias
        self._scaler: StandardScaler | None = None
        self._training_stats: dict | None = None

    @property
    def details(self) -> dict:
        base = super().details
        base.update({
            "scoring_function": self._scoring_function,
            "regularization_C": self._regularization_C,
            "bilinear_rank": self._bilinear_rank,
            "bilinear_batch_size": self._bilinear_batch_size,
            "class_weight": self._class_weight,
            "normalize_features": self._normalize_features,
            "standardize_features": self._standardize_features,
            "hidden_layer_sizes": self._hidden_layer_sizes,
            "learning_rate_init": self._learning_rate_init,
            "alpha": self._alpha,
            "max_iter": self._max_iter,
            "train_eval_points_path": (
                str(self._train_eval_points_path)
                if self._train_eval_points_path else None
            ),
            "is_trained": self._is_trained,
            "training_stats": self._training_stats,
        })
        return base

    @property
    def _is_trained(self) -> bool:
        if self._scoring_function == "bilinear":
            return self._W is not None
        return self._trained_model is not None

    # ------------------------------------------------------------------
    # Feature helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_vector(vec: np.ndarray) -> np.ndarray:
        """L2-normalize a vector (returns zero vector if norm is ~0)."""
        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            return vec
        return vec / norm

    def _prepare_pair(
        self,
        user_feat: np.ndarray,
        item_feat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Optionally L2-normalize, then return (u, v) pair."""
        if self._normalize_features:
            user_feat = self._normalize_vector(user_feat)
            item_feat = self._normalize_vector(item_feat)
        return user_feat, item_feat

    def _build_scoring_input(
        self,
        U: np.ndarray,
        V: np.ndarray,
    ) -> np.ndarray:
        """Build model-specific input matrix from user/item feature matrices.

        Used by diagonal and interaction_mlp scoring functions.
        """
        if self._scoring_function == "diagonal":
            return U * V
        elif self._scoring_function == "interaction_mlp":
            return np.concatenate([U * V, np.abs(U - V)], axis=1)
        else:
            raise ValueError(
                f"_build_scoring_input not applicable for {self._scoring_function!r}"
            )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, train_users: list[BaseUser] = None):
        """Train the supervised scoring function on evaluation points."""
        if self._train_eval_points_path is None:
            raise ValueError(
                "SupervisedTabularClassifier requires train_eval_points_path "
                "to be set (pass it at construction time or via construct_from_files)"
            )

        train_eval_points = self._load_train_eval_points()
        U, V, y = self._extract_feature_pairs(train_eval_points)

        if self._scoring_function == "diagonal":
            self._train_diagonal(U, V, y)
        elif self._scoring_function == "bilinear":
            self._train_bilinear(U, V, y)
        elif self._scoring_function == "interaction_mlp":
            self._train_interaction_mlp(U, V, y)
        else:
            raise ValueError(f"Unknown scoring_function: {self._scoring_function!r}")

    def _load_train_eval_points(self) -> list[UserInteractionsEvalPoint]:
        """Load training evaluation points from pickle file."""
        self._logger.info(
            f"Loading training eval points from {self._train_eval_points_path}"
        )
        print(f"Loading training eval points from {self._train_eval_points_path}")
        with open(self._train_eval_points_path, "rb") as f:
            eval_points = pickle.load(f)

        if not isinstance(eval_points, list) or len(eval_points) == 0:
            raise ValueError(
                f"Expected a non-empty list of eval points from "
                f"{self._train_eval_points_path}, got {type(eval_points)}"
            )

        # Refuse training pairs whose Amazon products have char-split metadata lists (a no-op for other
        # datasets: the Amazon schema module is then not even imported).
        if "llms_for_md.amazon_data.schema" in sys.modules:
            from llms_for_md.amazon_data.integrity import check_eval_points

            check_eval_points(eval_points, source=self._train_eval_points_path)

        self._logger.info(f"Loaded {len(eval_points)} training eval points")
        print(f"Loaded {len(eval_points)} training eval points")
        return eval_points

    def _extract_feature_pairs(
        self,
        eval_points: list[UserInteractionsEvalPoint],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract (U, V, y) matrices from evaluation points.

        Returns
        -------
        U : ndarray, shape (n_samples, d)
            User feature vectors.
        V : ndarray, shape (n_samples, d)
            Item feature vectors.
        y : ndarray, shape (n_samples,)
            Binary labels.
        """
        U_rows: list[np.ndarray] = []
        V_rows: list[np.ndarray] = []
        y_labels: list[int] = []

        for ep in eval_points:
            user_id = ep.user_profile.get_user_id()
            raw_user_feat = self.get_user_features(user_id)

            for item, label in zip(ep.items, ep.labels):
                raw_item_feat = self.get_item_features(item.get_item_id())
                u, v = self._prepare_pair(raw_user_feat, raw_item_feat)
                U_rows.append(u)
                V_rows.append(v)
                y_labels.append(int(label))

        U = np.array(U_rows, dtype=np.float32)
        V = np.array(V_rows, dtype=np.float32)
        y = np.array(y_labels, dtype=np.int32)

        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        self._logger.info(
            f"Training data: {len(y)} samples, {U.shape[1]} features, "
            f"{n_pos} positive ({100 * n_pos / len(y):.1f}%), "
            f"{n_neg} negative ({100 * n_neg / len(y):.1f}%)"
        )
        print(
            f"Training data: {len(y)} samples, {U.shape[1]} features, "
            f"{n_pos} positive ({100 * n_pos / len(y):.1f}%), "
            f"{n_neg} negative ({100 * n_neg / len(y):.1f}%)"
        )
        return U, V, y

    # ------------------------------------------------------------------
    # Diagonal training
    # ------------------------------------------------------------------

    def _train_diagonal(self, U: np.ndarray, V: np.ndarray, y: np.ndarray):
        """Train logistic regression on element-wise product u * v."""
        X = U * V

        if self._standardize_features:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)

        class_weight = self._class_weight if self._class_weight else None
        model = LogisticRegression(
            C=self._regularization_C,
            class_weight=class_weight,
            max_iter=self._max_iter or 1000,
            random_state=self.seed,
            solver="lbfgs",
        )

        self._logger.info("Training diagonal (logistic regression on u*v)...")
        print("Training diagonal (logistic regression on u*v)...")
        model.fit(X, y)
        self._trained_model = model

        train_acc = model.score(X, y)
        self._training_stats = {
            "scoring_function": "diagonal",
            "n_samples": len(y),
            "n_features": X.shape[1],
            "n_positive": int(y.sum()),
            "n_negative": int(len(y) - y.sum()),
            "train_accuracy": round(train_acc, 4),
        }
        self._logger.info(f"Training complete. Train accuracy: {train_acc:.4f}")
        print(f"Training complete. Train accuracy: {train_acc:.4f}")

    # ------------------------------------------------------------------
    # Bilinear training
    # ------------------------------------------------------------------

    def _bilinear_train_loop(self, U_t, V_t, y_t, sw_t, weight_param, b_param, optimizer,
                             reg_lambda, epochs, batch_size, low_rank):
        """Run the mini-batch Adam training loop for the bilinear model.

        Returns
        -------
        list[float]
            Per-epoch average loss values.
        """
        n = U_t.shape[0]
        n_batches = (n + batch_size - 1) // batch_size
        epoch_losses: list[float] = []

        for epoch in range(epochs):
            perm = torch.randperm(n)
            epoch_loss = 0.0

            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n)
                idx = perm[start:end]

                U_batch = U_t[idx]
                V_batch = V_t[idx]
                y_batch = y_t[idx]
                sw_batch = sw_t[idx]

                if low_rank:
                    Au = U_batch @ weight_param.T  # (batch, rank)
                    Av = V_batch @ weight_param.T  # (batch, rank)
                    logits = (Au * Av).sum(dim=1) + b_param
                else:
                    logits = (U_batch @ weight_param * V_batch).sum(dim=1) + b_param

                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, y_batch, weight=sw_batch, reduction="mean"
                )
                loss = bce + reg_lambda * (weight_param ** 2).sum()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * (end - start)

            epoch_loss /= n
            epoch_losses.append(epoch_loss)

            if epoch % 10 == 0 or epoch == epochs - 1:
                print(f"  Epoch {epoch:4d}/{epochs}: loss={epoch_loss:.6f}")

        return epoch_losses

    def _train_bilinear(self, U: np.ndarray, V: np.ndarray, y: np.ndarray):
        """Train bilinear form u^T W v + b via mini-batch Adam (PyTorch)."""
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for bilinear training but is not installed. "
                "Install it with: pip install torch"
            )

        d = U.shape[1]
        n = len(y)
        reg_lambda = 1.0 / max(self._regularization_C, 1e-8)
        epochs = self._max_iter if self._max_iter is not None else 100
        batch_size = self._bilinear_batch_size

        low_rank = self._bilinear_rank is not None
        if low_rank:
            rank = self._bilinear_rank
            n_params = rank * d + 1
        else:
            n_params = d * d + 1

        # Class weights for imbalanced data
        n_pos = int(y.sum())
        n_neg = n - n_pos
        if self._class_weight == "balanced" and n_pos > 0 and n_neg > 0:
            w_pos = float(n) / (2.0 * n_pos)
            w_neg = float(n) / (2.0 * n_neg)
            sample_weights_np = np.where(y == 1, w_pos, w_neg).astype(np.float32)
        else:
            sample_weights_np = np.ones(n, dtype=np.float32)

        self._logger.info(
            f"Training bilinear ({'low-rank ' + str(self._bilinear_rank) if low_rank else 'full-rank'}, "
            f"d={d}, params={n_params}, epochs={epochs}, batch_size={batch_size})..."
        )
        print(
            f"Training bilinear ({'low-rank ' + str(self._bilinear_rank) if low_rank else 'full-rank'}, "
            f"d={d}, params={n_params}, epochs={epochs}, batch_size={batch_size})..."
        )

        # Convert data to torch tensors (CPU, float32)
        U_t = torch.from_numpy(U).float()
        V_t = torch.from_numpy(V).float()
        y_t = torch.from_numpy(y.astype(np.float32)).float()
        sw_t = torch.from_numpy(sample_weights_np).float()

        # Initialize parameters
        torch.manual_seed(self.seed)
        if low_rank:
            weight_param = torch.nn.Parameter(torch.randn(rank, d) * 0.01)
        else:
            weight_param = torch.nn.Parameter(torch.randn(d, d) * 0.01)
        b_param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.Adam([
            {"params": [weight_param], "weight_decay": 0.0},
            {"params": [b_param], "weight_decay": 0.0},
        ], lr=1e-3)

        # Training loop
        epoch_losses = self._bilinear_train_loop(
            U_t, V_t, y_t, sw_t, weight_param, b_param, optimizer,
            reg_lambda, epochs, batch_size, low_rank,
        )
        final_loss = epoch_losses[-1] if epoch_losses else float("inf")

        # Extract trained parameters as numpy
        with torch.no_grad():
            if low_rank:
                A_np = weight_param.detach().numpy()
                self._W = (A_np.T @ A_np).astype(np.float32)
            else:
                self._W = weight_param.detach().numpy().astype(np.float32)
            self._b = float(b_param.detach().item())

        # Free torch tensors
        del U_t, V_t, y_t, sw_t, weight_param, b_param, optimizer

        # Compute training accuracy
        logits_np = np.sum((U @ self._W) * V, axis=1) + self._b
        train_preds = (expit(logits_np) >= 0.5).astype(int)
        train_acc = float(np.mean(train_preds == y))

        self._training_stats = {
            "scoring_function": "bilinear",
            "bilinear_rank": self._bilinear_rank,
            "n_samples": n,
            "n_features": d,
            "n_params": n_params,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "train_accuracy": round(train_acc, 4),
            "optimizer_converged": True,
            "optimizer_message": f"Completed {epochs} epochs, final_loss={final_loss:.6f}",
            "final_loss": round(float(final_loss), 6),
            "epoch_losses": [round(v, 6) for v in epoch_losses],
        }
        self._logger.info(
            f"Training complete. Train accuracy: {train_acc:.4f}, "
            f"epochs: {epochs}, final_loss: {final_loss:.6f}"
        )
        print(
            f"Training complete. Train accuracy: {train_acc:.4f}, "
            f"epochs: {epochs}, final_loss: {final_loss:.6f}"
        )

    # ------------------------------------------------------------------
    # Interaction MLP training
    # ------------------------------------------------------------------

    def _train_interaction_mlp(self, U: np.ndarray, V: np.ndarray, y: np.ndarray):
        """Train MLP on [u*v; |u-v|] interaction features."""
        X = self._build_scoring_input(U, V)

        if self._standardize_features:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)

        # Compute sample weights for class balancing
        sample_weight = None
        if self._class_weight == "balanced":
            n_pos = int(y.sum())
            n_neg = len(y) - n_pos
            if n_pos > 0 and n_neg > 0:
                w_pos = len(y) / (2.0 * n_pos)
                w_neg = len(y) / (2.0 * n_neg)
                sample_weight = np.where(y == 1, w_pos, w_neg).astype(np.float32)

        model = MLPClassifier(
            hidden_layer_sizes=self._hidden_layer_sizes,
            learning_rate_init=self._learning_rate_init,
            alpha=self._alpha,
            max_iter=self._max_iter or 500,
            random_state=self.seed,
            early_stopping=True,
            validation_fraction=0.1,
        )

        self._logger.info("Training interaction MLP on [u*v; |u-v|]...")
        print("Training interaction MLP on [u*v; |u-v|]...")
        if sample_weight is not None:
            model.fit(X, y, sample_weight=sample_weight)
        else:
            model.fit(X, y)
        self._trained_model = model

        train_acc = model.score(X, y)
        self._training_stats = {
            "scoring_function": "interaction_mlp",
            "n_samples": len(y),
            "n_features": X.shape[1],
            "n_positive": int(y.sum()),
            "n_negative": int(len(y) - y.sum()),
            "train_accuracy": round(train_acc, 4),
        }
        self._logger.info(f"Training complete. Train accuracy: {train_acc:.4f}")
        print(f"Training complete. Train accuracy: {train_acc:.4f}")

    # ------------------------------------------------------------------
    # Prediction helpers
    # ------------------------------------------------------------------

    def _require_trained(self):
        """Raise if the model has not been trained."""
        if not self._is_trained:
            raise RuntimeError(
                "SupervisedTabularClassifier must be fit before predictions. "
                "Call fit() first."
            )

    def _predict_from_X(self, X: np.ndarray) -> np.ndarray:
        """Apply optional StandardScaler and return P(class=1) via sklearn model."""
        if self._scaler is not None:
            X = self._scaler.transform(X)
        return self._trained_model.predict_proba(X)[:, 1].astype(np.float32)

    def _predict_bilinear(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Compute sigmoid(u^T W v + b) for each (u, v) pair."""
        scores = np.sum((U @ self._W) * V, axis=1) + self._b
        return expit(scores).astype(np.float32)

    def _score_pairs(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Score (user, item) pairs.  Returns P(interaction=1) as float32."""
        self._require_trained()
        if self._scoring_function == "bilinear":
            return self._predict_bilinear(U, V)
        else:
            X = self._build_scoring_input(U, V)
            return self._predict_from_X(X)

    def _collect_pairs(
        self,
        user_feat: np.ndarray,
        items,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build (U, V) matrices for one user and multiple items."""
        V_rows = []
        for item in items:
            raw_v = self.get_item_features(item.get_item_id())
            _, v = self._prepare_pair(user_feat, raw_v)
            V_rows.append(v)

        V = np.array(V_rows, dtype=np.float32)
        # Prepare user feat (normalize once, then tile)
        u, _ = self._prepare_pair(user_feat, V_rows[0])  # normalize user
        U = np.tile(u, (len(V_rows), 1))
        return U, V

    # ------------------------------------------------------------------
    # Prediction interface
    # ------------------------------------------------------------------

    def predict_proba_item_interaction(
        self,
        samples: Collection[UserItemInteractionEvalPoint],
        **kwargs,
    ) -> np.ndarray:
        """Predict interaction probability for each user-item pair."""
        U_rows, V_rows = [], []
        for sample in samples:
            raw_u = self.get_user_features(sample.user_profile.get_user_id())
            raw_v = self.get_item_features(sample.item.get_item_id())
            u, v = self._prepare_pair(raw_u, raw_v)
            U_rows.append(u)
            V_rows.append(v)

        U = np.array(U_rows, dtype=np.float32)
        V = np.array(V_rows, dtype=np.float32)
        return self._score_pairs(U, V)

    def predict_proba_user_interactions(
        self,
        samples: Collection[UserInteractionsEvalPoint],
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[np.ndarray]:
        """Predict interaction probabilities for each user's candidate items."""
        return [
            self.predict_proba_user_interactions_single_sample(sample)
            for sample in tqdm(
                samples, total=len(samples),
                desc="Predicting", disable=not show_pbar,
            )
        ]

    def predict_proba_user_interactions_single_sample(
        self,
        sample: UserInteractionsEvalPoint,
    ) -> np.ndarray:
        """Predict interaction probabilities for a single user's candidates."""
        user_feat = self.get_user_features(sample.user_profile.get_user_id())
        U, V = self._collect_pairs(user_feat, sample.items)
        return self._score_pairs(U, V)
