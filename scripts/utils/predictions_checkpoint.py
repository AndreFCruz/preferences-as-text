"""Utilities for resilient predictions checkpointing.

This module supports long-running evaluation scripts that produce expensive
LLM predictions. It provides:

- A deterministic run hash derived from configuration details.
- A shared cache root under ``~/.cache/llms_for_md`` (or XDG cache).
- A CSV-backed checkpoint writer that can resume by reading already-written
  predictions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, TYPE_CHECKING

import numpy as np
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from llms_for_md.classifiers.llm_base import BaseLLMClassifier
    from llms_for_md.eval_data import UserInteractionsEvalPoint


_LOGGER = logging.getLogger(__name__)


def default_cache_root() -> Path:
    """Return the default cache root directory.

    Preference order:
    1) ``LLMS_FOR_MD_CACHE_ROOT`` (explicit override)
    2) ``XDG_CACHE_HOME/llms_for_md`` (Linux convention)
    3) ``~/.cache/llms_for_md`` (fallback)

    Returns
    -------
    pathlib.Path
        Directory path used for persistent, shared cache artifacts.
    """
    explicit = os.environ.get("LLMS_FOR_MD_CACHE_ROOT")
    if explicit:
        return Path(explicit).expanduser()

    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "llms_for_md"

    return Path("~/.cache/llms_for_md").expanduser()


def compute_run_hash(run_details: dict[str, Any], *, length: int = 16) -> str:
    """Compute a deterministic run hash from a JSON-serializable dict.

    Parameters
    ----------
    run_details : dict[str, Any]
        Dictionary of run configuration details. Keys and values must be JSON
        serializable. Values are serialized using ``default=str`` as a fallback.
    length : int, optional
        Number of hex characters to return. Defaults to 16.

    Returns
    -------
    str
        Hex digest prefix identifying this run configuration.
    """
    if length <= 0:
        raise ValueError("length must be > 0")

    payload = json.dumps(
        run_details,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return digest[:length]


@dataclass(frozen=True)
class PredictionsCheckpointPaths:
    """Filesystem locations for a predictions checkpoint."""

    run_hash: str
    root_dir: Path

    @property
    def checkpoint_dir(self) -> Path:
        """Directory containing all checkpoint artifacts for this run."""
        return self.root_dir / "predictions_checkpoints" / self.run_hash

    @property
    def predictions_csv_path(self) -> Path:
        """CSV file containing flattened prediction rows."""
        return self.checkpoint_dir / "predictions.csv"

    @property
    def run_details_path(self) -> Path:
        """JSON file containing the full run_details dict."""
        return self.checkpoint_dir / "run_details.json"

    @property
    def state_path(self) -> Path:
        """JSON file tracking checkpoint progress."""
        return self.checkpoint_dir / "checkpoint_state.json"


class PredictionsCheckpointWriter:
    """Append-only CSV checkpoint writer with resume support.

    Parameters
    ----------
    paths : PredictionsCheckpointPaths
        Paths bundle for this run.
    fieldnames : list[str]
        CSV column order for prediction rows.
    """

    def __init__(self, *, paths: PredictionsCheckpointPaths, fieldnames: list[str]):
        self.paths = paths
        self.fieldnames = list(fieldnames)

        self.paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def write_run_details(self, run_details: dict[str, Any]) -> None:
        """Persist run details for debugging/provenance."""
        if self.paths.run_details_path.exists():
            return

        tmp = self.paths.run_details_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run_details, indent=2, default=str), encoding="utf-8")
        tmp.replace(self.paths.run_details_path)

    def load_done_keys_by_user(self) -> dict[str, set[str]]:
        """Load completed (user_id, item_id) keys from the checkpoint CSV.

        Returns
        -------
        dict[str, set[str]]
            Mapping from ``user_id`` to a set of completed ``item_id`` values.
        """
        done: dict[str, set[str]] = {}
        path = self.paths.predictions_csv_path
        if not path.exists():
            return done

        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return done
            for line_no, row in enumerate(reader, start=2):
                user_id = row.get("user_id")
                item_id = row.get("item_id")
                if not user_id or not item_id:
                    continue
                done.setdefault(user_id, set()).add(item_id)

        _LOGGER.info(
            "Loaded %d users with cached predictions from %s",
            len(done),
            path.as_posix(),
        )
        return done

    def append_rows(self, rows: Iterable[dict[str, Any]]) -> int:
        """Append prediction rows to the checkpoint CSV.

        Parameters
        ----------
        rows : Iterable[dict[str, Any]]
            Rows to append. Keys must include ``fieldnames`` entries.

        Returns
        -------
        int
            Number of rows written.
        """
        rows_list = list(rows)
        if not rows_list:
            return 0

        path = self.paths.predictions_csv_path
        is_new_file = (not path.exists()) or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            if is_new_file:
                writer.writeheader()
            for row in rows_list:
                writer.writerow({k: row.get(k) for k in self.fieldnames})
        return len(rows_list)

    def write_state(self, state: dict[str, Any]) -> None:
        """Write checkpoint progress state atomically."""
        tmp = self.paths.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        tmp.replace(self.paths.state_path)


# ---------------------------------------------------------------------------
# Checkpointed LLM prediction orchestration
# ---------------------------------------------------------------------------

CHECKPOINT_FIELDNAMES = [
    "user_id", "item_id", "user_idx", "item_idx",
    "label", "prob_neg", "prob_pos",
]


def _truncate_partial_users(
    writer: PredictionsCheckpointWriter,
    eval_points: list[UserInteractionsEvalPoint],
) -> dict[str, set[str]]:
    """Remove checkpoint rows for incompletely-predicted users.

    A user is considered complete only when the checkpoint contains rows for
    *all* expected items.  Partial rows (from a crash mid-user) are discarded
    so the user will be re-predicted from scratch on resume.

    Returns
    -------
    dict[str, set[str]]
        Cleaned mapping from ``user_id`` to the set of completed ``item_id``
        values (only fully-complete users).
    """
    done_keys = writer.load_done_keys_by_user()
    if not done_keys:
        return done_keys

    expected_items: dict[str, set[str]] = {}
    for pt in eval_points:
        uid = pt.user_profile.get_user_id()
        expected_items[uid] = {item.get_item_id() for item in pt.items}

    complete_users: set[str] = set()
    partial_users: set[str] = set()
    for uid, cached_items in done_keys.items():
        if uid in expected_items and cached_items == expected_items[uid]:
            complete_users.add(uid)
        else:
            partial_users.add(uid)

    if not partial_users:
        return done_keys

    _LOGGER.warning(
        "Discarding partial checkpoint data for %d user(s): %s",
        len(partial_users),
        sorted(partial_users)[:5],
    )

    # Rewrite CSV keeping only complete users
    csv_path = writer.paths.predictions_csv_path
    rows_to_keep: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("user_id") in complete_users:
                rows_to_keep.append(row)

    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=writer.fieldnames)
        csv_writer.writeheader()
        for row in rows_to_keep:
            csv_writer.writerow({k: row.get(k) for k in writer.fieldnames})
    tmp.replace(csv_path)

    return {uid: done_keys[uid] for uid in complete_users}


def _reconstruct_predictions_from_checkpoint(
    writer: PredictionsCheckpointWriter,
    n_users: int,
) -> list[np.ndarray]:
    """Read checkpoint CSV and build per-user prediction arrays.

    Parameters
    ----------
    writer : PredictionsCheckpointWriter
        Writer whose CSV contains the prediction rows.
    n_users : int
        Total number of users (determines output list length).

    Returns
    -------
    list[np.ndarray]
        Per-user prediction arrays, each of shape ``(n_items, 2)``.
    """
    rows_by_user: dict[int, list[tuple[int, float, float]]] = {}
    csv_path = writer.paths.predictions_csv_path
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for line_no, row in enumerate(reader, start=2):
            try:
                user_idx = int(row["user_idx"])
                item_idx = int(row["item_idx"])
                prob_neg = float(row["prob_neg"])
                prob_pos = float(row["prob_pos"])
            except (csv.Error, KeyError, ValueError, TypeError):
                _LOGGER.warning(
                    "Skipping corrupt CSV row at line %d in %s", line_no, csv_path,
                )
                continue
            rows_by_user.setdefault(user_idx, []).append(
                (item_idx, prob_neg, prob_pos)
            )

    predictions: list[np.ndarray] = []
    for ui in range(n_users):
        items = rows_by_user.get(ui, [])
        items.sort(key=lambda t: t[0])
        if items:
            predictions.append(
                np.array([[pn, pp] for _, pn, pp in items], dtype=np.float32)
            )
        else:
            predictions.append(np.empty((0, 2), dtype=np.float32))
    return predictions


def profile_text_hash(eval_point: UserInteractionsEvalPoint, *, length: int = 16) -> str | None:
    """Hash of the user's text profile (the prompt input), or None when the user has no text profile.

    ``eval_point.hash()`` covers the user id, interaction count and candidate-set statistics only, so two
    runs with regenerated profiles for the same users and candidates would otherwise share a checkpoint
    and silently reuse the old answers.
    """
    text = getattr(eval_point.user_profile, "text_profile", None)
    if not text:
        return None
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:length]


def _holds_amazon_products(eval_points: list[UserInteractionsEvalPoint]) -> bool:
    """Whether the eval points score ``AmazonProduct`` items (duck-typed: no Amazon import for other datasets)."""
    for pt in eval_points:
        items = getattr(pt, "items", None)
        if not isinstance(items, (list, tuple)):
            continue
        for item in items:
            cls = type(item)
            return cls.__name__ == "AmazonProduct" and cls.__module__ == "llms_for_md.amazon_data.schema"
    return False


def user_prompt_hash(eval_point: UserInteractionsEvalPoint, *, length: int = 16) -> str:
    """Hash of every prompt sent for this user (one per candidate item, in order)."""
    digest = hashlib.sha256()
    for item_point in eval_point.construct_item_wise_eval_points():
        prompt = item_point.get_X()
        digest.update(str(prompt).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:length]


def build_run_details(
    *,
    classifier: BaseLLMClassifier,
    eval_points: list[UserInteractionsEvalPoint],
) -> dict[str, Any]:
    """Run details whose hash identifies a checkpoint: classifier config, users, candidates and profile texts.

    For Amazon eval points the run details also hold ``prompt_hashes``, one hash per user over that user's rendered
    prompts: ``eval_point.hash()`` and the profile hash ignore the item text, so without it a run could resume
    the answers of a run whose product metadata rendered differently. Other datasets get no such key.
    """
    run_details = {
        "classifier": classifier.details,
        "n_users": len(eval_points),
        "user_hashes": [pt.hash() for pt in eval_points],
        "profile_text_hashes": [profile_text_hash(pt) for pt in eval_points],
    }
    if _holds_amazon_products(eval_points):
        run_details["prompt_hashes"] = [user_prompt_hash(pt) for pt in eval_points]
    return run_details


def run_checkpointed_llm_predictions(
    *,
    classifier: BaseLLMClassifier,
    eval_points: list[UserInteractionsEvalPoint],
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    wandb_config: dict[str, Any] | None = None,
) -> list[np.ndarray]:
    """Run LLM predictions with per-user checkpointing.

    After each user's predictions are computed, they are appended to a CSV
    checkpoint file under the shared cache directory (see
    :func:`default_cache_root`).  On restart (e.g. after HTCondor preemption),
    completed users are skipped and predictions are loaded from the checkpoint.

    Checkpoints are stored under ``~/.cache/llms_for_md/`` (not the
    per-run results directory) so they survive manual re-submissions that
    create a new timestamped results directory.

    Parameters
    ----------
    classifier : BaseLLMClassifier
        The LLM classifier to use for predictions.
    eval_points : list[UserInteractionsEvalPoint]
        Per-user evaluation points, in the order they should be predicted.
    wandb_project : str, optional
        If set, log per-user inference metrics (throughput, prob_pos summary,
        running AUC, cache-hit count) to W&B under this project. Expects
        ``WANDB_API_KEY`` in the environment (loaded from repo .env on
        submitter, forwarded to compute nodes by ``HtcondorJob``). Disabled
        when unset.
    wandb_run_name : str, optional
        Override the W&B run name. Defaults to ``run_hash``.
    wandb_config : dict, optional
        Extra fields to record under ``wandb.config`` (e.g. eval split,
        n_users, model_name). Merged on top of the defaults derived here.
    """
    # 1. Build run details for deterministic hashing
    run_details = build_run_details(classifier=classifier, eval_points=eval_points)
    run_hash = compute_run_hash(run_details)

    # 2. Set up checkpoint writer
    paths = PredictionsCheckpointPaths(
        run_hash=run_hash, root_dir=default_cache_root(),
    )
    writer = PredictionsCheckpointWriter(
        paths=paths, fieldnames=CHECKPOINT_FIELDNAMES,
    )
    writer.write_run_details(run_details)

    # 3. Load existing checkpoint, discard partial users
    done_keys = _truncate_partial_users(writer, eval_points)

    # 4. Pre-expand per-user eval points (cheap, no API calls)
    llm_eval_points = [
        pt.construct_item_wise_eval_points() for pt in eval_points
    ]

    # 5. Count cached users for progress reporting
    n_cached = sum(
        1 for pt in eval_points
        if pt.user_profile.get_user_id() in done_keys
    )
    n_total = len(eval_points)
    if n_cached > 0:
        _LOGGER.warning(
            "Resuming from checkpoint: %d/%d users already completed (%s)",
            n_cached, n_total, paths.predictions_csv_path,
        )
        print(
            f"WARNING: Resuming from checkpoint: {n_cached}/{n_total} users "
            f"already completed ({paths.predictions_csv_path})"
        )

    # 6. Optional W&B logging setup. wandb is imported lazily so this module
    # stays importable in CI / stub environments where wandb is absent.
    wandb_run = _maybe_init_wandb_run(
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name or run_hash,
        wandb_config={
            "run_hash": run_hash,
            "n_users": n_total,
            "n_users_cached_at_start": n_cached,
            "predictions_csv": paths.predictions_csv_path.as_posix(),
            "classifier": classifier.details,
            **(wandb_config or {}),
        },
    )

    # 7. Prediction loop with per-user checkpointing. Wrap in try/finally so
    # wandb.finish() always runs — otherwise a mid-loop crash (e.g. CUDA OOM)
    # leaves the W&B run hanging in "failed" state instead of "crashed", and
    # the partial telemetry never gets flushed.
    n_done = n_cached
    n_items_done = 0
    n_off_format = 0  # Items where prob_pos ∈ [0.49, 0.51] — uniform/no signal.
    running_labels: list[float] = []
    running_probs: list[float] = []
    t_start = time.time()
    wandb_exit_code = 0
    try:
        pbar = tqdm(
            enumerate(eval_points),
            total=n_total,
            initial=n_cached,
            desc="Running LLM predictions",
        )
        for user_idx, pt in pbar:
            user_id = pt.user_profile.get_user_id()
            if user_id in done_keys:
                continue

            preds = classifier.predict_proba(
                samples=llm_eval_points[user_idx], show_pbar=False,
            )
            if preds.ndim == 1:
                # predict_proba returned P(positive) only; expand to [P(neg), P(pos)]
                preds = np.stack([1 - preds, preds], axis=1)

            rows = [
                {
                    "user_id": user_id,
                    "item_id": llm_eval_points[user_idx][item_idx].item.get_item_id(),
                    "user_idx": user_idx,
                    "item_idx": item_idx,
                    "label": float(llm_eval_points[user_idx][item_idx].label),
                    "prob_neg": float(preds[item_idx, 0]),
                    "prob_pos": float(preds[item_idx, 1]),
                }
                for item_idx in range(len(llm_eval_points[user_idx]))
            ]
            writer.append_rows(rows)

            n_done += 1
            writer.write_state({
                "completed_users": n_done,
                "total_users": n_total,
            })

            if wandb_run is not None:
                user_probs = preds[:, 1].astype(np.float32)
                n_items_done += len(rows)
                n_off_format += int(np.sum(np.abs(user_probs - 0.5) < 0.01))
                running_labels.extend(float(r["label"]) for r in rows)
                running_probs.extend(user_probs.tolist())

                elapsed = max(time.time() - t_start, 1e-6)
                log_dict = {
                    "users_done": n_done,
                    "users_per_min": ((n_done - n_cached) / elapsed) * 60.0,
                    "off_format_rate": n_off_format / max(n_items_done, 1),
                }
                running_auc = _safe_running_auc(running_labels, running_probs)
                if running_auc is not None:
                    log_dict["running_auc"] = running_auc
                wandb_run.log(log_dict, step=n_done)
    except BaseException:
        wandb_exit_code = 1
        raise
    finally:
        if wandb_run is not None:
            try:
                wandb_run.finish(exit_code=wandb_exit_code)
            except Exception as exc:  # noqa: BLE001 - never block on telemetry
                _LOGGER.warning("wandb.finish() failed: %s", exc)

    # 8. Reconstruct full predictions from checkpoint
    return _reconstruct_predictions_from_checkpoint(writer, n_total)


def _maybe_init_wandb_run(
    *,
    wandb_project: str | None,
    wandb_run_name: str,
    wandb_config: dict[str, Any],
):
    """Init a W&B run if ``wandb_project`` is set; otherwise return None.

    Failure modes (missing wandb package, missing API key, network down) are
    logged at WARNING and treated as opt-out — inference must not block on
    telemetry.
    """
    if not wandb_project:
        return None

    try:
        import wandb  # type: ignore[import-not-found]
    except ImportError:
        _LOGGER.warning(
            "wandb_project=%r requested but `wandb` package not importable; "
            "continuing without W&B logging.",
            wandb_project,
        )
        return None

    try:
        return wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config=wandb_config,
            reinit=True,
            job_type="inference",
        )
    except Exception as exc:  # noqa: BLE001 - never let telemetry break the run
        _LOGGER.warning(
            "wandb.init(project=%r) failed (%s); continuing without W&B.",
            wandb_project, exc,
        )
        return None


def _safe_running_auc(labels: list[float], probs: list[float]) -> float | None:
    """Compute ROC-AUC over the running prediction stream, or None if undefined.

    AUC is undefined when only one class is observed so far; returning None
    keeps the W&B chart clean (no spurious 0.0/1.0 spikes early in the run).
    """
    if len(labels) < 5:
        return None
    if len({int(round(y)) for y in labels}) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, probs))
    except Exception:  # noqa: BLE001
        return None
