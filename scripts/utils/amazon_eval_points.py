"""Amazon eval-point handling shared by the Amazon scripts.

- :func:`eval_points_dir_arg`: ``--eval-points-dir none`` (never read or write eval points).
- :func:`stamp_amazon_eval_points`: Amazon pickles are self-describing (:class:`EvalPointsList` with the parser
  version), so loaders can tell them from plain-list pickles.
- :func:`resolve_eval_points_file`: the eval-points glob, which never silently picks one of several candidates
  once any of them is a stamped file.
- :func:`check_profiles_match_eval_points`: an eval point never silently keeps the profile text embedded in its
  pickle.
- :func:`eval_points_provenance`: file, sha256 and metadata of the eval points a run scored.
"""
from __future__ import annotations

import hashlib
import logging
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from llms_for_md.amazon_data.integrity import AMAZON_PRODUCT_PARSER_VERSION
from llms_for_md.eval_data.candidate_sets import (
    EVAL_POINTS_METADATA_SCHEMA_VERSION,
    PAPER_CANDIDATE_SET,
    EvalPointsList,
    eval_points_metadata,
    is_eval_points_list_file,
)

_LOGGER = logging.getLogger(__name__)

#: Value of ``--eval-points-dir`` that switches eval-point files off (never read, never written).
NO_EVAL_POINTS_DIR = "none"


class AmbiguousEvalPointsError(RuntimeError):
    """Several eval-point files match the split and generation hashes and at least one is a stamped file."""


def eval_points_dir_arg(value: str) -> Path | str:
    """argparse type for ``--eval-points-dir``: a directory, or ``none`` (:data:`NO_EVAL_POINTS_DIR`)."""
    if value.strip().lower() == NO_EVAL_POINTS_DIR:
        return NO_EVAL_POINTS_DIR
    return Path(value)


def resolve_eval_points_dir_arg(value: Path | str | None, default: Path) -> Path | None:
    """``None`` (flag not given) -> ``default``; ``none`` -> ``None`` (no eval-point files); else the directory."""
    if value is None:
        return default
    if isinstance(value, str) and value == NO_EVAL_POINTS_DIR:
        return None
    return Path(value)


def code_commit(repo_root: Path | None = None) -> str | None:
    """HEAD commit of the checkout the scripts run from, or ``None`` when git is unavailable."""
    root = repo_root or Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def stamp_amazon_eval_points(
    eval_points: Sequence[Any],
    *,
    eval_data_split: Any,
    generation_params: Mapping[str, Any],
    eval_split: str,
    builder: str,
    extra_metadata: Mapping[str, Any] | None = None,
) -> EvalPointsList:
    """Wrap freshly generated Amazon eval points in an :class:`EvalPointsList` carrying their build metadata."""
    metadata: dict[str, Any] = {
        "schema_version": EVAL_POINTS_METADATA_SCHEMA_VERSION,
        "candidate_set": PAPER_CANDIDATE_SET,
        "eval_split": eval_split,
        "generation_params": dict(generation_params),
        "generation_hash": eval_data_split.generation_hash(**generation_params),
        "split_hash": eval_data_split.hash(),
        "db_hash": eval_data_split.db.hash(),
        "builder": builder,
        "amazon_product_parser_version": AMAZON_PRODUCT_PARSER_VERSION,
        "code_commit": code_commit(),
    }
    metadata.update(extra_metadata or {})
    return EvalPointsList(eval_points, metadata=metadata)


def resolve_eval_points_file(eval_points_dir: Path, *, split_hash: str, generation_hash: str) -> Path | None:
    """The eval-points file of ``eval_points_dir`` for these hashes, or ``None`` when there is none.

    The file name encodes neither the profiled-user set nor the code version, so several files can match:

    - one match: that file;
    - several, none stamped (plain-list pickles): the lexicographically last one, with a WARNING listing all of
      them;
    - several, at least one stamped (an :class:`EvalPointsList`): :class:`AmbiguousEvalPointsError`. Pass the file
      explicitly with ``--eval-points-path``.
    """
    matches = sorted(eval_points_dir.glob(f"eval-points_*_split-{split_hash}_{generation_hash}.pkl"))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    stamped = [path for path in matches if is_eval_points_list_file(path)]
    names = [path.name for path in matches]
    if stamped:
        raise AmbiguousEvalPointsError(
            f"{len(matches)} eval-point files in {eval_points_dir} match split {split_hash} / generation "
            f"{generation_hash} and {len(stamped)} of them are stamped files: {names}. The file name does "
            "not identify the profiled users or the parser version; pass the intended file with --eval-points-path."
        )
    _LOGGER.warning(
        "%d unstamped eval-point files match split %s / generation %s; using the lexicographically last one (%s), "
        "not the most recent. All matches: %s",
        len(matches), split_hash, generation_hash, matches[-1].name, names,
    )
    return matches[-1]


def check_profiles_match_eval_points(
    eval_points: Sequence[Any],
    profiles: Mapping[str, Mapping[str, Any]],
    *,
    strict: bool,
    profiles_source: Any = None,
) -> dict[str, list[str]]:
    """Compare the profile text embedded in loaded eval points with the profile JSON, before it is re-applied.

    Re-applying profiles skips users that are absent from the JSON, so such a user would silently be scored on the
    text embedded in the pickle. Reported: users ``missing`` from the JSON (or without text there) and users whose
    embedded, non-empty text ``differs`` from the JSON's. With ``strict`` (LLM classifiers, which read the text) either
    raises ``ValueError``; otherwise it is logged as a WARNING. An empty embedded text is filled from the JSON.
    """
    missing: list[str] = []
    differing: list[str] = []
    for point in eval_points:
        user = point.user_profile
        user_id = user.get_user_id()
        stored_text = (profiles.get(user_id) or {}).get("text_profile") or ""
        embedded_text = user.text_profile or ""
        if not stored_text:
            missing.append(user_id)
        elif embedded_text and embedded_text != stored_text:
            differing.append(user_id)
    if missing or differing:
        msg = (
            f"Profiles of the loaded eval points do not match {profiles_source or 'the profile JSON'}: "
            f"{len(missing)} of {len(eval_points)} users have no profile text there (e.g. {missing[:3]}) and "
            f"{len(differing)} have a different text embedded in the pickle (e.g. {differing[:3]}). Eval points and "
            "profiles must come from the same profile file (for a replay of an old run: the profile JSON that run "
            "used)."
        )
        if strict:
            raise ValueError(msg)
        _LOGGER.warning("%s Continuing because this classifier does not read the profile text.", msg)
    return {"missing": missing, "differing": differing}


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def eval_points_provenance(path: Path | None, eval_points: Any, *, loaded_from_disk: bool) -> dict[str, Any]:
    """What a run scored: the resolved eval-points file, its sha256 and its embedded metadata (``None`` if plain)."""
    meta = eval_points_metadata(eval_points)
    return {
        "file": path.as_posix() if path else None,
        "sha256": sha256_of_file(path) if path and path.is_file() else None,
        "loaded_from_disk": loaded_from_disk,
        "stamped": meta is not None,
        "metadata": meta,
    }
