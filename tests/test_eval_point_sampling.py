from __future__ import annotations

from unittest.mock import MagicMock

from scripts.utils.commons import sample_eval_points_by_user_id


def _make_point(user_id: str):
    pt = MagicMock()
    pt.user_profile.get_user_id.return_value = user_id
    return pt


def test_sample_eval_points_by_user_id_is_order_invariant():
    all_points_a = [_make_point(f"user_{i:04d}") for i in range(50)]
    all_points_b = list(reversed(all_points_a))

    sampled_a = sample_eval_points_by_user_id(all_points_a, n_eval_users=10, seed=123)
    sampled_b = sample_eval_points_by_user_id(all_points_b, n_eval_users=10, seed=123)

    assert [pt.user_profile.get_user_id() for pt in sampled_a] == [
        pt.user_profile.get_user_id() for pt in sampled_b
    ]


def test_sample_eval_points_by_user_id_returns_all_when_requested_more_than_available():
    all_points = [_make_point(f"user_{i:04d}") for i in range(5)]
    sampled = sample_eval_points_by_user_id(all_points, n_eval_users=999, seed=123)
    assert len(sampled) == 5
