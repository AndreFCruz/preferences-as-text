"""Shared helpers for user preference profile generation scripts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

import numpy as np
from tqdm.auto import tqdm

from llms_for_md.eval_data import UserInteractionsEvalDataSplit
from llms_for_md.generic_data import BaseUser
from llms_for_md.utils import get_params_with_prefix

from .serialized_eval_points import SerializedEvalPoints

UserSequence = Sequence[BaseUser]
_UserT = TypeVar("_UserT")

__all__ = [
    "generate_eval_points_if_requested",
    "maybe_subsample_users",
]


def maybe_subsample_users(
    users: Sequence[_UserT],
    n_eval_users: int | None,
    seed: int,
) -> list[_UserT]:
    """Optionally down-sample a user collection.

    Parameters
    ----------
    users : Sequence
        Collection of user objects from which to sample.
    n_eval_users : int or None
        Target number of users. When ``None``, the original collection is
        returned unchanged.
    seed : int
        Random seed forwarded to :class:`numpy.random.RandomState`.

    Returns
    -------
    list
        Either ``users`` converted to a list or a randomly sampled subset.
    """
    users_list = list(users)
    if n_eval_users is None:
        return users_list

    if len(users_list) > n_eval_users:
        logging.info("Sub-sampling to %d users for profile generation.", n_eval_users)
        rng = np.random.RandomState(seed)
        sampled = rng.choice(users_list, size=n_eval_users, replace=False)
        return list(sampled)

    logging.warning(
        "Requested %d users for profile generation, but only %d available. Using all available users.",
        n_eval_users,
        len(users_list),
    )
    return users_list


def _get_user_groups_for_split(
    eval_data_split: UserInteractionsEvalDataSplit,
    eval_split: str,
) -> tuple[UserSequence, UserSequence, UserSequence]:
    """Return all user lists tied to ``eval_split``.

    Parameters
    ----------
    eval_data_split : llms_for_md.eval_data.UserInteractionsEvalDataSplit
        Data split holding cached user partitions.
    eval_split : {"test", "validation"}
        Split identifier specifying which cached attributes to return.

    Returns
    -------
    tuple of sequences
        Tuple with the full users, profile users, and evaluation users.

    Raises
    ------
    ValueError
        If ``eval_split`` is not ``"test"`` or ``"validation"``.
    """
    if eval_split == "test":
        return (
            eval_data_split.test_users,
            eval_data_split.test_users_profile_data,
            eval_data_split.test_users_eval_data,
        )
    if eval_split == "validation":
        return (
            eval_data_split.val_users,
            eval_data_split.val_users_profile_data,
            eval_data_split.val_users_eval_data,
        )
    raise ValueError(f"Invalid eval split: {eval_split}")


def generate_eval_points_if_requested(
    *,
    eval_points_dir: Path | None,
    eval_split: str,
    eval_data_split: UserInteractionsEvalDataSplit,
    eval_params: Mapping[str, Any],
    serialized_profiles,
    model_name: str,
    n_eval_users: int | None = None,
    stamp_points: Callable[..., list[Any]] | None = None,
    overwrite: bool = True,
) -> list[Any] | None:
    """Materialize evaluation points when ``eval_points_dir`` is provided.

    Parameters
    ----------
    eval_points_dir : pathlib.Path or None
        Destination directory for serialized evaluation points. When ``None``,
        no evaluation data is generated.
    eval_split : {"test", "validation"}
        Dataset split to evaluate.
    eval_data_split : llms_for_md.eval_data.UserInteractionsEvalDataSplit
        Data split used to produce evaluation points.
    eval_params : Mapping[str, Any]
        Full evaluation parameter dictionary, typically sourced from CLI flags.
    serialized_profiles : SerializedUserProfiles
        Serialized profiles handle used to ensure user objects contain profile
        text before generating evaluation data.
    model_name : str
        Model identifier used to construct standardized filenames.
    n_eval_users : int or None, optional
        Optional cap on how many users to include when generating evaluation
        points. When ``None``, all users with profiles are included.
    stamp_points : callable or None, optional
        ``stamp_points(eval_points, generation_params=...)`` returns the object
        to pickle instead of the plain list (the Amazon script wraps the points
        with their build metadata). Default ``None``: the plain list.
    overwrite : bool, optional
        Passed to :meth:`SerializedEvalPoints.save`. Default ``True`` (unchanged
        behaviour); the Amazon script passes ``False`` so an existing pickle is
        never replaced.

    Returns
    -------
    list or None
        Materialized evaluation points or ``None`` when no directory is
        provided.

    Raises
    ------
    ValueError
        If ``eval_split`` is invalid.
    """
    if not eval_points_dir:
        return None

    for group in _get_user_groups_for_split(eval_data_split, eval_split):
        serialized_profiles.apply_to_users(group)

    data_kwargs = get_params_with_prefix(eval_params, "data")
    data_kwargs.setdefault("filter_users_without_profiles", True)
    data_kwargs["eval_split"] = eval_split
    if n_eval_users is not None:
        data_kwargs["n_users"] = n_eval_users

    eval_points = list(
        tqdm(
            eval_data_split.generate_evaluation_data_points(**data_kwargs),
            desc="Generating evaluation points",
        )
    )

    eval_points_path = SerializedEvalPoints.get_eval_points_file_path(
        eval_points_dir=eval_points_dir,
        eval_data_split=eval_data_split,
        eval_data_points=eval_points,
        model_name=model_name,
        generation_params=data_kwargs,
        eval_split=eval_split,
    )

    if stamp_points is not None:
        eval_points = stamp_points(eval_points, generation_params=data_kwargs)

    serialized_eval_points = SerializedEvalPoints(eval_points_path)
    if overwrite:
        serialized_eval_points.save(eval_points)
    else:
        serialized_eval_points.save(eval_points, overwrite=False)

    print(f"Saved {len(eval_points)} eval points to `{eval_points_path.as_posix()}`")
    return eval_points
