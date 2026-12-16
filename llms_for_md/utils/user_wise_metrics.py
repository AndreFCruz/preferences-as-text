"""User-wise metric loaders for plot scripts.

The per-user metrics are ROC AUC, NDCG@10, MRR, Recall@10 and Precision@10.

For ``user_wise_auc`` the value is already stored in
``eval_stats.json::eval_metrics`` (see
``scripts/utils/eval_artifacts.py``). For other ranking metrics it is
computed on demand from the predictions CSV next to the eval-stats JSON,
and the result (both the mean and the per-user series) is written to a
sidecar JSON so subsequent plot runs are cheap.

Sidecar location: ``<prefix>_user_wise_extras.json``, alongside
``<prefix>_eval_stats.json`` / ``<prefix>_predictions.csv``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

SUPPORTED_METRICS: tuple[str, ...] = (
    "user_wise_auc",
    "user_wise_ndcg_at_10",
    "user_wise_mrr",
    "user_wise_recall_at_10",
    "user_wise_precision_at_10",
)

# y-axis / plot-label rendering for each metric. Keep these short — they
# go onto crowded figures.
METRIC_DISPLAY_LABEL: dict[str, str] = {
    "user_wise_auc": "ROC AUC",
    "user_wise_ndcg_at_10": "NDCG@10",
    "user_wise_mrr": "MRR",
    "user_wise_recall_at_10": "Recall@10",
    "user_wise_precision_at_10": "Precision@10",
}

# Filename-safe slug per metric; injected into every output PNG/PDF so a
# single ``imgs/`` tree can host the AUC, NDCG and MRR renders side by side.
METRIC_FILENAME_SLUG: dict[str, str] = {
    "user_wise_auc": "auc",
    "user_wise_ndcg_at_10": "ndcg-at-10",
    "user_wise_mrr": "mrr",
    "user_wise_recall_at_10": "recall-at-10",
    "user_wise_precision_at_10": "precision-at-10",
}

# Maps metric keys to the column-label suffix used by
# ``scripts/results/summarize_best_results.py::format_markdown`` when it
# emits SUMMARY.md tables (e.g. "Val AUC" / "Test MRR"). Must stay in sync
# with that file's ``METRIC_COLUMNS``. Plot scripts that parse SUMMARY.md
# look up columns by header name (not position) so adding/removing metric
# columns can't silently shift values.
SUMMARY_METRIC_COLUMN_LABEL: dict[str, str] = {
    "user_wise_auc": "AUC",
    "user_wise_precision_at_10": "P@10",
    "user_wise_recall_at_10": "R@10",
    "user_wise_mrr": "MRR",
    "user_wise_ndcg_at_10": "NDCG@10",
    "ndcg_at_10": "NDCG@10 (CSV)",
    "stratified_auc": "Strat. AUC (k<80)",
}

# Default base name for the per-class symlink directory written by
# ``scripts/results/summarize_best_results.py``. Variant filters extend this
# base (e.g. ``all-selected-models-cf-alpha1``); ``selected_models_dirname``
# stamps the selection metric onto whichever base is supplied.
DEFAULT_SELECTED_MODELS_BASE = "all-selected-models"


def metric_display_label(metric: str) -> str:
    """Short label used on plot axes / titles (e.g. 'ROC AUC')."""
    return METRIC_DISPLAY_LABEL.get(metric, metric.replace("_", " ").title())


def metric_filename_slug(metric: str) -> str:
    """Filename-safe slug for *metric* (e.g. 'ndcg-at-10')."""
    return METRIC_FILENAME_SLUG.get(metric, metric.replace("_", "-"))


def summary_column_label(metric: str) -> str | None:
    """Return the SUMMARY.md column-label suffix for *metric*.

    e.g. ``user_wise_mrr`` → ``"MRR"`` (used by callers to build header
    names like ``"Val MRR"`` / ``"Test MRR"``). Returns ``None`` for
    metrics not present in any SUMMARY.md.
    """
    return SUMMARY_METRIC_COLUMN_LABEL.get(metric)


def _locate_summary_table_column(lines: list[str], column_name: str
                                 ) -> tuple[int, int] | None:
    """Find the header row of the main SUMMARY.md metrics table and the
    index of *column_name* in it. Returns ``(header_idx, col_idx)`` or
    ``None`` if either is missing."""
    header_idx = next(
        (i for i, line in enumerate(lines) if line.startswith("| Model")),
        None,
    )
    if header_idx is None:
        return None
    header_cells = [c.strip() for c in lines[header_idx].strip("|").split("|")]
    try:
        return header_idx, header_cells.index(column_name)
    except ValueError:
        return None


def _find_summary_row_cell(lines: list[str], header_idx: int, col_idx: int,
                           model_label_prefix: str) -> str | None:
    """Walk the main metrics table after *header_idx* and return the
    *col_idx*-th cell of the first row whose Model cell starts with
    *model_label_prefix*. Stops at the first non-``|`` line (footnote or
    ``## Run Directories``)."""
    for line in lines[header_idx + 2:]:
        if not line.startswith("|"):
            break
        if "---" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells:
            continue
        model = cells[0].rstrip(" *")
        if not model.startswith(model_label_prefix):
            continue
        return cells[col_idx] if col_idx < len(cells) else None
    return None


def parse_summary_metric_value(summary_path: Path,
                               model_label_prefix: str,
                               split: str,
                               metric: str) -> float | None:
    """Read the value of *metric* for *split* from the first row whose
    Model cell starts with *model_label_prefix* in a SUMMARY.md emitted by
    ``scripts/results/summarize_best_results.py``.

    Header lookup is by **name**, not position — the SUMMARY layout depends
    on ``METRIC_COLUMNS`` and ``--show-config``, both of which can change.

    Returns ``None`` on any miss: file not found, header missing, model
    row missing, cell empty/dash, or value unparseable.
    """
    if split not in ("validation", "test"):
        raise ValueError(
            f"split must be 'validation' or 'test', got {split!r}")
    label = summary_column_label(metric)
    if label is None:
        return None
    column_name = f"{'Val' if split == 'validation' else 'Test'} {label}"

    summary_path = Path(summary_path)
    if not summary_path.is_file():
        return None
    try:
        lines = summary_path.read_text().splitlines()
    except OSError:
        return None

    located = _locate_summary_table_column(lines, column_name)
    if located is None:
        return None
    header_idx, col_idx = located
    cell = _find_summary_row_cell(
        lines, header_idx, col_idx, model_label_prefix)
    if cell is None or cell in ("", "-"):
        return None
    try:
        return float(cell)
    except ValueError:
        return None


_SEL_SUFFIX_RE = re.compile(r"_sel-([A-Za-z0-9._-]+)$")


def selected_models_dirname(base: str = DEFAULT_SELECTED_MODELS_BASE,
                            selection_metric: str = "user_wise_auc") -> str:
    """Return the per-metric symlinks-dir name, e.g.
    ``all-selected-models_sel-auc`` or
    ``all-selected-models-cf-alpha1_sel-mrr``.

    Idempotent for matching slug: if *base* already ends with
    ``_sel-<slug>`` matching *selection_metric*, returns *base* unchanged
    so pre-stamped CLI flags survive a second pass.

    Raises ``ValueError`` when *base* is stamped with a *different*
    metric's slug, to surface a likely user error (e.g. passing
    ``--variants ..._sel-mrr --selection-metric user_wise_auc`` would
    silently produce ``..._sel-mrr_sel-auc`` and look up a non-existent
    directory).
    """
    if not base:
        base = DEFAULT_SELECTED_MODELS_BASE
    target_slug = metric_filename_slug(selection_metric)
    suffix = f"_sel-{target_slug}"
    match = _SEL_SUFFIX_RE.search(base)
    if match is None:
        return f"{base}{suffix}"
    existing_slug = match.group(1)
    if existing_slug == target_slug:
        return base
    matching_metric = next(
        (m for m in SUPPORTED_METRICS
         if metric_filename_slug(m) == existing_slug),
        None,
    )
    hint = (f"pass --selection-metric {matching_metric}"
            if matching_metric is not None
            else f"strip the trailing _sel-{existing_slug}")
    raise ValueError(
        f"variant {base!r} is stamped with _sel-{existing_slug} "
        f"but selection_metric is {selection_metric!r} "
        f"(slug={target_slug!r}); {hint} or drop the suffix.")


# ── Per-user computation ────────────────────────────────────────────────────

def _paper_comparisons():
    """Ascending bitonic merges for the paper's 50-item candidate lists."""
    # Merge adjacent sorted blocks. Compare mirrored elements first, then
    # compare pairs at decreasing distances. Missing lanes act as +infinity.
    for width in (2, 4, 8, 16, 32, 64):
        distance = width // 2
        while distance:
            mask = width - 1 if distance == width // 2 else distance
            for i in range(50):
                j = i ^ mask
                if i < j < 50:
                    yield i, j
            distance //= 2


_PAPER_COMPARISONS = tuple(_paper_comparisons())


def paper_argsort(scores: np.ndarray) -> np.ndarray:
    """Match the paper's NumPy 2.3.5 AVX2 tie order on every CPU.

    The published metrics depend on the input order when scores tie. Use
    the same compare-exchange sequence for tied 50-item lists, swapping
    only strict inversions. Other sizes retain NumPy's usual behavior.
    """
    if scores.shape != (50,) or not np.isfinite(scores).all():
        return np.argsort(scores)
    values = scores.tolist()
    if len(set(values)) == 50:
        return np.argsort(scores)
    order = list(range(50))
    for i, j in _PAPER_COMPARISONS:
        if values[order[i]] > values[order[j]]:
            order[i], order[j] = order[j], order[i]
    return np.asarray(order, dtype=np.intp)


def _ndcg_at_k(labels: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    if labels.size == 0:
        return float("nan")
    order = paper_argsort(-scores)
    ranked = labels[order][:k]
    discounts = np.log2(np.arange(1, ranked.size + 1) + 1)
    dcg = float(np.sum((2 ** ranked - 1) / discounts))
    ideal = np.sort(labels)[::-1][:k]
    idcg = float(np.sum((2 ** ideal - 1) / discounts[:ideal.size]))
    return dcg / idcg if idcg > 0 else 0.0


def _precision_at_k(labels: np.ndarray, scores: np.ndarray,
                    k: int = 10) -> float:
    if labels.size == 0:
        return float("nan")
    order = paper_argsort(-scores)
    topk = labels[order][:k]
    return float(topk.sum()) / float(k)


def _recall_at_k(labels: np.ndarray, scores: np.ndarray,
                 k: int = 10) -> float:
    if labels.size == 0:
        return float("nan")
    total_pos = float(labels.sum())
    if total_pos == 0.0:
        return float("nan")
    order = paper_argsort(-scores)
    topk = labels[order][:k]
    return float(topk.sum()) / total_pos


def _reciprocal_rank(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.size == 0:
        return float("nan")
    order = paper_argsort(-scores)
    ranked = labels[order]
    hits = np.where(ranked == 1)[0]
    if hits.size == 0:
        return 0.0
    return 1.0 / float(hits[0] + 1)


def _user_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC for a single user (Mann-Whitney U). NaN when AUC
    is undefined (all labels equal)."""
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, labels.size + 1, dtype=float)
    # Average ranks for ties (matches sklearn's roc_auc_score semantics).
    uniq, inv, counts = np.unique(scores, return_inverse=True,
                                  return_counts=True)
    if counts.max() > 1:
        sums = np.bincount(inv, weights=ranks)
        avg = sums / counts
        ranks = avg[inv]
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def compute_per_user_metric_from_df(df: pd.DataFrame, metric: str
                                    ) -> pd.Series:
    """Return a ``user_id``-indexed :class:`pd.Series` of the per-user
    metric. The aggregate ("user_wise_*") value is the mean of this series.

    Expects the predictions DataFrame to carry ``user_id``, ``label`` and
    ``score`` columns (the canonical schema written by
    ``scripts/utils/eval_artifacts.py``).
    """
    if metric == "user_wise_auc":
        fn = _user_auc
    elif metric == "user_wise_ndcg_at_10":
        fn = lambda lab, sc: _ndcg_at_k(lab, sc, k=10)  # noqa: E731
    elif metric == "user_wise_mrr":
        fn = _reciprocal_rank
    elif metric == "user_wise_recall_at_10":
        fn = lambda lab, sc: _recall_at_k(lab, sc, k=10)  # noqa: E731
    elif metric == "user_wise_precision_at_10":
        fn = lambda lab, sc: _precision_at_k(lab, sc, k=10)  # noqa: E731
    else:
        raise ValueError(f"unsupported metric: {metric!r}")

    score_col = "score" if "score" in df.columns else "class1_score"
    if score_col not in df.columns or "label" not in df.columns:
        raise ValueError("predictions DataFrame missing 'score'/'label'")

    def _apply(g: pd.DataFrame) -> float:
        return fn(g["label"].to_numpy().astype(float),
                  g[score_col].to_numpy().astype(float))

    return df.groupby("user_id", sort=False)[["label", score_col]].apply(_apply)


def compute_per_user_metric_from_csv(csv_path: Path, metric: str
                                     ) -> pd.Series:
    """Read a predictions CSV and return per-user metric values.

    Top-level so it's picklable for ``multiprocessing.Pool``.
    """
    df = pd.read_csv(csv_path, index_col=False,
                     usecols=["user_id", "score", "label"])
    return compute_per_user_metric_from_df(df, metric)


# ── Sidecar cache ───────────────────────────────────────────────────────────

def sidecar_path_for(eval_stats_path: Path) -> Path:
    """Return ``<prefix>_user_wise_extras.json`` next to *eval_stats_path*."""
    name = eval_stats_path.name
    if name.endswith("_eval_stats.json"):
        stem = name[: -len("_eval_stats.json")]
        return eval_stats_path.with_name(f"{stem}_user_wise_extras.json")
    return eval_stats_path.with_name(eval_stats_path.stem + "_user_wise_extras.json")


def _load_sidecar(path: Path) -> dict:
    try:
        with open(path) as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w") as fh:
            json.dump(payload, fh)
        tmp.replace(path)
    except OSError:
        # Best-effort caching — never let a cache-write failure derail
        # plot generation. Leftover .tmp will be overwritten next call.
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def find_predictions_csv(eval_stats_path: Path) -> Path | None:
    """Locate the predictions CSV that matches *eval_stats_path*.

    Convention: ``<prefix>_eval_stats.json`` ↔ ``<prefix>_predictions.csv``.
    Allow a single unnamed alternative only when the directory is unambiguous.
    """
    name = eval_stats_path.name
    if name.endswith("_eval_stats.json"):
        cand = eval_stats_path.with_name(
            name[: -len("_eval_stats.json")] + "_predictions.csv")
        if cand.exists():
            return cand
    matches = list(eval_stats_path.parent.glob("*_predictions.csv"))
    if len(matches) == 1 and len(list(eval_stats_path.parent.glob("*eval_stats.json"))) <= 1:
        return matches[0]
    return None


def latest_predictions_csv(directory: Path) -> Path | None:
    """Return the predictions for the latest run in a selected model directory."""
    files = sorted(directory.glob("*eval_stats.json"))
    if files:
        return find_predictions_csv(files[-1])
    matches = list(directory.glob("*_predictions.csv"))
    return matches[0] if len(matches) == 1 else None


RANKING_VERSION = 1


def load_aggregate_metric(eval_stats_path: Path,
                          eval_stats: Mapping,
                          metric: str,
                          *, write_cache: bool = True) -> float | None:
    """Return the *aggregate* (mean over users) value of *metric* for one
    eval-stats record.

    For ``user_wise_auc`` reads directly from ``eval_metrics``. For the two
    ranking metrics, checks the sidecar JSON first; on miss, computes from
    the predictions CSV and (optionally) writes back to the sidecar.
    Returns ``None`` when the inputs needed for computation are missing.
    """
    em = eval_stats.get("eval_metrics") or {}
    if metric == "user_wise_auc":
        v = em.get("user_wise_auc")
        return float(v) if v is not None else None

    # `user_wise_precision_at_10` is already serialized into
    # `eval_metrics` by every CF eval-stats writer, so the cheap path
    # short-circuits here. The other ranking metrics (NDCG@10, MRR,
    # Recall@10) fall through to the sidecar / CSV path.
    cached_in_em = em.get(metric)
    if cached_in_em is not None:
        return float(cached_in_em)

    if metric not in {"user_wise_ndcg_at_10", "user_wise_mrr",
                      "user_wise_recall_at_10", "user_wise_precision_at_10"}:
        return None

    sidecar = sidecar_path_for(eval_stats_path)
    cached = _load_sidecar(sidecar)
    entry = cached.get(metric)
    has_mean = isinstance(entry, dict) and "mean" in entry
    if has_mean and entry.get("ranking_version") == RANKING_VERSION:
        return float(entry["mean"])

    csv = find_predictions_csv(eval_stats_path)
    if csv is None:
        # The paper archive intentionally stores only means for most sweep runs.
        return float(entry["mean"]) if has_mean else None
    try:
        series = compute_per_user_metric_from_csv(csv, metric)
    except (ValueError, OSError):
        return None
    mean = float(series.mean()) if len(series) else None
    if mean is None or not np.isfinite(mean):
        return None
    if write_cache and not has_mean:
        cached[metric] = {"mean": mean, "ranking_version": RANKING_VERSION}
        _atomic_write_json(sidecar, cached)
    return mean
