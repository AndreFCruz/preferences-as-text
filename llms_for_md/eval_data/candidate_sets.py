"""Eval-point lists that carry their build metadata.

A set of eval points can be pickled as an :class:`EvalPointsList`: a ``list`` of eval points (every consumer that
iterates a pickled list keeps working) that also carries the ``metadata`` of its build, including the generation
parameters and hash. Such a file is self-describing: it can be told apart from a plain-list pickle without unpickling
it, and its content can be validated against the embedded generation hash.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

# Value of the ``candidate_set`` metadata key for candidates drawn by
# ``UserInteractionsEvalDataSplit.generate_evaluation_data_points``.
PAPER_CANDIDATE_SET = "P"
EVAL_POINTS_METADATA_SCHEMA_VERSION = 1


class EvalPointsList(list):
    """A list of eval points that carries its build metadata through pickling.

    ``pickle`` stores a list subclass as its items plus its ``__dict__``, so ``metadata`` survives a round trip
    while consumers that only iterate the list are unaffected. Keys (schema 1): ``schema_version``,
    ``candidate_set``, ``eval_split``, ``generation_params`` (the kwargs of
    ``UserInteractionsEvalDataSplit.generation_hash``), ``generation_hash``, ``split_hash``, ``db_hash`` and
    ``builder``, plus any key the builder adds.
    """

    def __init__(self, points: Iterable[Any] = (), metadata: Mapping[str, Any] | None = None):
        super().__init__(points)
        self.metadata: dict[str, Any] = dict(metadata or {})


EVAL_POINTS_LIST_MARKER = b"EvalPointsList"


def is_eval_points_list_file(path: str | Path, head_bytes: int = 1024) -> bool:
    """Cheap header check (no unpickling): does the pickle at ``path`` hold an :class:`EvalPointsList`?

    ``pickle`` writes a list subclass's class reference before its items (a plain list starts with EMPTY_LIST), so a
    self-describing set names ``llms_for_md.eval_data.candidate_sets`` / ``EvalPointsList`` within its first bytes.
    """
    with open(path, "rb") as fh:
        head = fh.read(head_bytes)
    return __name__.encode() in head and EVAL_POINTS_LIST_MARKER in head


def eval_points_metadata(points: Any) -> dict[str, Any] | None:
    """The build metadata of a self-describing set, or ``None`` (a plain list)."""
    meta = getattr(points, "metadata", None)
    if isinstance(meta, dict) and meta.get("generation_hash"):
        return meta
    return None


__all__ = [
    "PAPER_CANDIDATE_SET",
    "EVAL_POINTS_METADATA_SCHEMA_VERSION",
    "EVAL_POINTS_LIST_MARKER",
    "EvalPointsList",
    "is_eval_points_list_file",
    "eval_points_metadata",
]
