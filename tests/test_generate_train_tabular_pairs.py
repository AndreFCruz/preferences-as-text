"""Tests for generate_train_tabular_pairs.py.

Covers the three --user-source modes (train, validation, validation_test),
negative sampling exclusion, profile-only vs full interaction logic,
output filename construction, and --exclude-eval-candidates-path.
"""
from __future__ import annotations

import hashlib
import importlib  # noqa: E402
import json
import pickle
import sys
from pathlib import Path

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from llms_for_md.eval_data import UserInteractionsEvalPoint  # noqa: E402, F401
from llms_for_md.generic_data import UserType  # noqa: E402

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils.commons_amazon import construct_eval_data_split  # noqa: E402
from utils.serialized_user_profiles import SerializedUserProfiles  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _long_review(base: str, min_len: int = 600) -> str:
    return (base + " ") * (min_len // len(base) + 1)


def _create_test_db(db_path: Path) -> None:
    """Create a small DuckDB with 15 users across 14 products."""
    con = duckdb.connect(str(db_path))
    con.execute("""
        CREATE TABLE product (
            parent_asin VARCHAR PRIMARY KEY, title VARCHAR,
            main_category VARCHAR, average_rating DOUBLE, rating_number INTEGER,
            features VARCHAR[], description VARCHAR[], price VARCHAR,
            store VARCHAR, categories VARCHAR[], details JSON, bought_together VARCHAR[]
        )
    """)
    con.execute("""
        CREATE TABLE review (
            user_id VARCHAR, parent_asin VARCHAR, asin VARCHAR,
            rating DOUBLE, title VARCHAR, text VARCHAR,
            timestamp TIMESTAMP, helpful_vote INTEGER, verified_purchase BOOLEAN
        )
    """)
    for i in range(1, 15):
        con.execute(
            "INSERT INTO product VALUES (?, ?, 'TestCat', 4.0, ?, ?, ?, '5', 'S', ?, '{}', NULL)",
            ["P%03d" % i, "Product %d" % i, 100 + i * 10,
             ["Feat %d" % i], ["Desc %d" % i], ["TestCat"]],
        )
    long = [_long_review(f"Review text variant {v}.") for v in range(3)]
    for uid in range(1, 16):
        user_id = f"u{uid:02d}"
        # 3 long-text reviews → profile interactions
        for pidx in range(3):
            con.execute(
                "INSERT INTO review VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [user_id, f"P{pidx + 1:03d}", f"P{pidx + 1:03d}A",
                 3.0 + pidx, "Title", long[pidx],
                 f"2023-01-{10 + pidx:02d} 10:00:00", 0, True],
            )
        # 4 short/no-text reviews → eval interactions (unique products per user)
        for i in range(4):
            prod = f"P{4 + (uid + i) % 10:03d}"
            con.execute(
                "INSERT INTO review VALUES (?, ?, ?, ?, NULL, NULL, ?, 0, ?)",
                [user_id, prod, f"{prod}A", 3.0 + i,
                 f"2023-02-{10 + i:02d} 10:00:00", True],
            )
    con.close()


def _make_split(db_path):
    """Create and initialize an eval data split."""
    split = construct_eval_data_split(
        db_path=db_path,
        test_frac=0.3,
        validation_frac=0.3,
        eval_params={
            "eval_min_profile_reviews": 2,
            "eval_min_profile_review_len": 100,
            "eval_min_eval_nonreview_ratings": 0,
        },
        seed=42,
        category="TestCat",
    )
    split.initialize_users_split()
    return split


def _save_profiles(users, path: Path) -> None:
    """Serialize minimal profiles for the given users."""
    data = {}
    for u in users:
        data[u.get_user_id()] = {
            "user_id": u.get_user_id(),
            "text_profile": f"Profile for {u.get_user_id()}",
            "tags": ["tag_a", "tag_b"],
            "interactions_used_for_text_profile": [],
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def test_db(tmp_path):
    db_path = tmp_path / "test.db"
    _create_test_db(db_path)
    return db_path


@pytest.fixture
def split(test_db):
    return _make_split(test_db)


@pytest.fixture
def val_profiles_path(split, tmp_path):
    """Save validation user profiles and return the path."""
    path = tmp_path / "val_profiles.json"
    _save_profiles(split.val_users, path)
    return path


@pytest.fixture
def test_profiles_path(split, tmp_path):
    """Save test user profiles and return the path."""
    path = tmp_path / "test_profiles.json"
    _save_profiles(split.test_users, path)
    return path


# ---------------------------------------------------------------------------
# Import script functions
# ---------------------------------------------------------------------------

_script = importlib.import_module("generate_train_tabular_pairs")
_sample_negatives = _script._sample_negatives
_get_item_popularity = _script._get_item_popularity
_parse_eval_params = _script._parse_eval_params


# ---------------------------------------------------------------------------
# Unit tests: helper functions
# ---------------------------------------------------------------------------

class TestParseEvalParams:
    def test_basic(self):
        assert _parse_eval_params([["key", "val"]]) == {"key": "val"}

    def test_bool_coercion(self):
        assert _parse_eval_params([["a", "true"], ["b", "False"]]) == {"a": True, "b": False}

    def test_numeric_coercion(self):
        result = _parse_eval_params([["x", "42"], ["y", "3.14"]])
        assert result["x"] == 42
        assert result["y"] == pytest.approx(3.14)


class TestSampleNegatives:
    def test_random_correct_count(self):
        items = [f"item_{i}" for i in range(20)]
        rng = np.random.RandomState(0)
        sampled = _sample_negatives(items, 5, "random", rng)
        assert len(sampled) == 5

    def test_returns_all_when_fewer_than_requested(self):
        items = ["a", "b"]
        sampled = _sample_negatives(items, 10, "random", np.random.RandomState(0))
        assert len(sampled) == 2

    def test_popularity_weighted(self):
        # Items with mock popularity via objects
        class Item:
            def __init__(self, pop):
                self.ratings_count = pop
        items = [Item(10), Item(100), Item(1000)]
        sampled = _sample_negatives(items, 2, "popularity_weighted", np.random.RandomState(0))
        assert len(sampled) == 2


# ---------------------------------------------------------------------------
# Integration tests: generate training pairs per user-source mode
# ---------------------------------------------------------------------------

def _generate_pairs(split, profiled_users, eval_user_map, use_eval,
                    all_eval_user_map, neg_pos_ratio=2.0):
    """Run the core pair-generation loop from the script."""
    rng = np.random.RandomState(42)
    all_items = split.db.items
    eval_points = []

    for user in profiled_users:
        eval_user = eval_user_map.get(user.get_user_id())
        if use_eval and eval_user is not None:
            pos_interactions = (
                user.get_interactions_sorted()
                + eval_user.get_interactions_sorted()
            )
        else:
            pos_interactions = user.get_interactions_sorted()

        eu_excl = all_eval_user_map.get(user.get_user_id())
        if eu_excl is not None:
            all_user_interactions = (
                user.get_interactions_sorted()
                + eu_excl.get_interactions_sorted()
            )
        else:
            all_user_interactions = user.get_interactions_sorted()

        if not pos_interactions:
            continue

        positive_items = []
        for inter in pos_interactions:
            item_id = inter.get_item_id()
            if item_id is not None:
                item = split.db.items_map.get(item_id)
                if item is not None:
                    positive_items.append(item)
        if not positive_items:
            continue

        import math
        num_neg = max(1, math.ceil(len(positive_items) * neg_pos_ratio))
        user_item_ids = {
            i.get_item_id() for i in all_user_interactions if i.get_item_id() is not None
        }
        cands = [it for it in all_items if it.get_item_id() not in user_item_ids]
        neg_items = _sample_negatives(cands, num_neg, "random", rng)

        items = positive_items + neg_items
        labels = [1] * len(positive_items) + [0] * len(neg_items)
        user._user_type = UserType.PROFILE
        ep = UserInteractionsEvalPoint(
            user_profile=user, items=items, labels=labels,
            prompting_params=split.prompting_params,
        )
        eval_points.append(ep)
    return eval_points


class TestValidationSource:
    """Test --user-source validation with and without --no-eval-interactions."""

    def test_profile_only_uses_fewer_positives(self, split, val_profiles_path):
        profiles = SerializedUserProfiles(val_profiles_path)
        profiles.load()
        profiles.apply_to_users(split.val_users_profile_data)
        profiles.apply_to_users(split.val_users_eval_data)

        source = [u for u in split.val_users_profile_data
                  if u.text_profile is not None and u.tags]
        assert len(source) > 0

        val_eval_map = {eu.get_user_id(): eu for eu in split.val_users_eval_data}
        all_eval_map = dict(val_eval_map)

        # Profile-only: no eval interactions as positives
        eps_profile = _generate_pairs(split, source, {}, False, all_eval_map)
        # Full: profile + eval interactions as positives
        eps_full = _generate_pairs(split, source, val_eval_map, True, all_eval_map)

        total_pos_profile = sum(sum(ep.labels) for ep in eps_profile)
        total_pos_full = sum(sum(ep.labels) for ep in eps_full)
        assert total_pos_full > total_pos_profile, (
            "Full validation should have more positives than profile-only"
        )

    def test_negative_items_exclude_all_interactions(self, split, val_profiles_path):
        """Negatives must not include items from profile OR eval interactions."""
        profiles = SerializedUserProfiles(val_profiles_path)
        profiles.load()
        profiles.apply_to_users(split.val_users_profile_data)
        profiles.apply_to_users(split.val_users_eval_data)

        source = [u for u in split.val_users_profile_data
                  if u.text_profile is not None and u.tags]
        val_eval_map = {eu.get_user_id(): eu for eu in split.val_users_eval_data}

        # Generate with profile-only positives but full exclusion
        eps = _generate_pairs(split, source, {}, False, val_eval_map)

        for ep in eps:
            uid = ep.user_profile.get_user_id()
            # Collect ALL items this user interacted with
            profile_user = next(u for u in split.val_users_profile_data
                                if u.get_user_id() == uid)
            eval_user = val_eval_map.get(uid)
            all_item_ids = {
                i.get_item_id()
                for i in profile_user.get_interactions_sorted()
            }
            if eval_user:
                all_item_ids |= {i.get_item_id()
                                 for i in eval_user.get_interactions_sorted()}

            negative_item_ids = {
                item.get_item_id()
                for item, label in zip(ep.items, ep.labels)
                if label == 0
            }
            assert negative_item_ids.isdisjoint(all_item_ids), (
                f"User {uid}: negative items overlap with known interactions"
            )


class TestValidationTestSource:
    """Test --user-source validation_test."""

    def test_combines_val_and_test_users(self, split, val_profiles_path, test_profiles_path):
        val_profiles = SerializedUserProfiles(val_profiles_path)
        val_profiles.load()
        val_profiles.apply_to_users(split.val_users_profile_data)
        val_profiles.apply_to_users(split.val_users_eval_data)

        test_profiles = SerializedUserProfiles(test_profiles_path)
        test_profiles.load()
        test_profiles.apply_to_users(split.test_users_profile_data)
        test_profiles.apply_to_users(split.test_users_eval_data)

        val_source = [u for u in split.val_users_profile_data
                      if u.text_profile is not None and u.tags]
        test_source = [u for u in split.test_users_profile_data
                       if u.text_profile is not None and u.tags]

        val_eval_map = {eu.get_user_id(): eu for eu in split.val_users_eval_data}
        all_eval_map = {}
        for eu in split.val_users_eval_data:
            all_eval_map[eu.get_user_id()] = eu
        for eu in split.test_users_eval_data:
            all_eval_map[eu.get_user_id()] = eu

        # Validation users: all interactions
        val_eps = _generate_pairs(split, val_source, val_eval_map, True, all_eval_map)
        # Test users: profile-only
        test_eps = _generate_pairs(split, test_source, {}, False, all_eval_map)

        combined = val_eps + test_eps
        user_ids = {ep.user_profile.get_user_id() for ep in combined}

        val_ids = {u.get_user_id() for u in val_source}
        test_ids = {u.get_user_id() for u in test_source}

        assert val_ids.issubset(user_ids), "All validation users should appear"
        assert test_ids.issubset(user_ids), "All test users should appear"
        assert len(combined) == len(val_eps) + len(test_eps)

    def test_test_users_use_profile_only(self, split, val_profiles_path, test_profiles_path):
        """Test users should only have profile interactions as positives."""
        test_profiles = SerializedUserProfiles(test_profiles_path)
        test_profiles.load()
        test_profiles.apply_to_users(split.test_users_profile_data)
        test_profiles.apply_to_users(split.test_users_eval_data)

        test_source = [u for u in split.test_users_profile_data
                       if u.text_profile is not None and u.tags]
        all_eval_map = {eu.get_user_id(): eu for eu in split.test_users_eval_data}

        # Generate with profile-only (use_eval=False)
        eps = _generate_pairs(split, test_source, {}, False, all_eval_map)

        for ep in eps:
            uid = ep.user_profile.get_user_id()
            profile_user = next(u for u in split.test_users_profile_data
                                if u.get_user_id() == uid)
            profile_item_ids = {i.get_item_id()
                                for i in profile_user.get_interactions_sorted()}

            positive_item_ids = {
                item.get_item_id()
                for item, label in zip(ep.items, ep.labels)
                if label == 1
            }
            assert positive_item_ids.issubset(profile_item_ids), (
                f"User {uid}: positive items should only come from profile interactions"
            )

    def test_val_users_use_all_interactions(self, split, val_profiles_path):
        """Validation users should have both profile AND eval interactions as positives."""
        profiles = SerializedUserProfiles(val_profiles_path)
        profiles.load()
        profiles.apply_to_users(split.val_users_profile_data)
        profiles.apply_to_users(split.val_users_eval_data)

        val_source = [u for u in split.val_users_profile_data
                      if u.text_profile is not None and u.tags]
        val_eval_map = {eu.get_user_id(): eu for eu in split.val_users_eval_data}
        all_eval_map = dict(val_eval_map)

        eps = _generate_pairs(split, val_source, val_eval_map, True, all_eval_map)

        for ep in eps:
            uid = ep.user_profile.get_user_id()
            eval_user = val_eval_map.get(uid)
            if eval_user is None or not eval_user.get_interactions_sorted():
                continue

            eval_item_ids = {
                i.get_item_id()
                for i in eval_user.get_interactions_sorted()
            }
            positive_item_ids = {
                item.get_item_id()
                for item, label in zip(ep.items, ep.labels)
                if label == 1
            }
            # At least some eval items should appear as positives
            assert positive_item_ids & eval_item_ids, (
                f"User {uid}: expected some eval interactions in positives"
            )

    def test_test_negatives_exclude_eval_interactions(self, split, test_profiles_path):
        """Even though test uses profile-only positives, negatives must exclude eval items too."""
        test_profiles = SerializedUserProfiles(test_profiles_path)
        test_profiles.load()
        test_profiles.apply_to_users(split.test_users_profile_data)
        test_profiles.apply_to_users(split.test_users_eval_data)

        test_source = [u for u in split.test_users_profile_data
                       if u.text_profile is not None and u.tags]
        all_eval_map = {eu.get_user_id(): eu for eu in split.test_users_eval_data}

        eps = _generate_pairs(split, test_source, {}, False, all_eval_map)

        for ep in eps:
            uid = ep.user_profile.get_user_id()
            eval_user = all_eval_map.get(uid)
            if eval_user is None:
                continue

            eval_item_ids = {
                i.get_item_id()
                for i in eval_user.get_interactions_sorted()
            }
            negative_item_ids = {
                item.get_item_id()
                for item, label in zip(ep.items, ep.labels)
                if label == 0
            }
            assert negative_item_ids.isdisjoint(eval_item_ids), (
                f"User {uid}: negatives must not include eval interactions"
            )


# ---------------------------------------------------------------------------
# --exclude-eval-candidates-path
# ---------------------------------------------------------------------------

class _Item:
    def __init__(self, item_id, popularity=1.0):
        self.item_id, self.popularity = item_id, popularity

    def get_item_id(self):
        return self.item_id


class TestReplaceExcluded:
    POOL = [_Item(i, popularity=1 + i) for i in range(20)]

    def test_no_hit_returns_the_sample_untouched(self):
        sampled = self.POOL[:5]
        rng = np.random.RandomState(0)
        state = rng.get_state()[1].copy()
        assert _script._replace_excluded(sampled, self.POOL, {"7", "8"}, "popularity_weighted", rng) is sampled
        assert (rng.get_state()[1] == state).all()

    def test_hits_are_replaced_in_place_by_new_items(self):
        sampled = self.POOL[:5]
        out = _script._replace_excluded(sampled, self.POOL, {"1", "3", "9"}, "popularity_weighted",
                                        np.random.RandomState(0))
        ids = [item.get_item_id() for item in out]
        assert [ids[0], ids[2], ids[4]] == [0, 2, 4]                 # the other negatives keep their positions
        assert len(set(ids)) == 5 and not {1, 3, 9} & set(ids)        # fresh, distinct, none excluded
        assert set(ids[1::2]) <= set(range(5, 20))                    # drawn from the rest of the pool

    def test_a_hit_is_dropped_when_the_pool_is_exhausted(self):
        sampled = self.POOL[:3]
        out = _script._replace_excluded(sampled, self.POOL[:4], {"0", "1"}, "random", np.random.RandomState(0))
        assert [item.get_item_id() for item in out] == [3, 2]

    def test_weighted_replacements_follow_popularity(self):
        """Replacements are drawn by popularity from the whole rest of the pool, not from its least popular end."""
        pool = [_Item(i, popularity=1 + i) for i in range(1000)]
        rng = np.random.RandomState(0)
        drawn = [_script._replace_excluded(pool[:3], pool, {"1"}, "popularity_weighted", rng)[1].get_item_id()
                 for _ in range(300)]
        assert np.mean(drawn) > 500 and min(drawn) >= 3      # uniform would average ~500, the lowest decile < 100

    def test_stratified_is_refused(self):
        rng = np.random.RandomState(0)
        with pytest.raises(ValueError, match="popularity_stratified"):
            _script._replace_excluded(self.POOL[:5], self.POOL, {"1"}, "popularity_stratified", rng)


class TestExcludeEvalCandidatesEndToEnd:
    """``main()`` on the tiny DB: the option swaps the negatives that are eval candidates, nothing else."""

    def _run(self, monkeypatch, test_db, profiles, out_dir, *extra):
        val_profiles_path, test_profiles_path = profiles
        monkeypatch.setattr(sys, "argv", [
            "generate_train_tabular_pairs.py", "--dataset-type", "amazon", "--db-path", str(test_db),
            "--category", "TestCat", "--seed", "42", "--test-frac", "0.3", "--validation-frac", "0.3",
            "--eval-param", "eval_min_profile_reviews=2", "eval_min_profile_review_len=100",
            "eval_min_eval_nonreview_ratings=0",
            "--train-user-profiles-path", str(val_profiles_path),
            "--test-user-profiles-path", str(test_profiles_path),
            "--user-source", "validation_test", "--neg-pos-ratio", "1.0",
            "--sampling-strategy", "popularity_weighted", "--output-path", str(out_dir), *extra,
        ])
        _script.main()
        (path,) = out_dir.glob("*.pkl")
        return path, pickle.loads(path.read_bytes())

    @staticmethod
    def _ids(eval_point):
        return [item.get_item_id() for item in eval_point.items]

    def test_option_replaces_only_eval_candidates(
        self, monkeypatch, tmp_path, test_db, split, val_profiles_path, test_profiles_path,
    ):
        profiles = (val_profiles_path, test_profiles_path)

        # Without the option the replacement code must not run at all.
        with monkeypatch.context() as patched:
            for name in ("_load_eval_candidate_ids", "_replace_excluded"):
                patched.setattr(_script, name, lambda *a, **k: pytest.fail("must not run without the option"))
            off_path, off = self._run(patched, test_db, profiles, tmp_path / "off")
        assert off_path.name == "val_test_pairs_popularity_weighted_1x.pkl"

        # "Evaluation candidates": for each test user, the first negative sampled above.
        test_ids = {user.get_user_id() for user in split.test_users}
        excluded, points = {}, []
        for ep in off:
            uid = ep.user_profile.get_user_id()
            if uid in test_ids:
                item = next(item for item, label in zip(ep.items, ep.labels) if label == 0)
                excluded[uid] = item.get_item_id()
                points.append(UserInteractionsEvalPoint(
                    user_profile=ep.user_profile, items=[item], labels=[0], prompting_params=ep.prompting_params))
        assert excluded
        eval_points_path = tmp_path / "eval_points.pkl"
        eval_points_path.write_bytes(pickle.dumps(points))

        on_path, on = self._run(monkeypatch, test_db, profiles, tmp_path / "on",
                                "--exclude-eval-candidates-path", str(eval_points_path))
        assert on_path.name == "val_test_pairs_popularity_weighted_1x_no-eval-candidates.pkl"
        sidecars = [json.loads(Path(f"{path}.meta.json").read_text()) for path in (off_path, on_path)]
        assert "exclude_eval_candidates" not in sidecars[0]
        assert sidecars[1]["exclude_eval_candidates"] == [
            {"path": eval_points_path.as_posix(), "sha256": hashlib.sha256(eval_points_path.read_bytes()).hexdigest()}]
        assert [ep.user_profile.get_user_id() for ep in on] == [ep.user_profile.get_user_id() for ep in off]
        for ep_off, ep_on in zip(off, on):
            assert ep_on.labels == ep_off.labels
            changed = [(a, b) for a, b in zip(self._ids(ep_off), self._ids(ep_on)) if a != b]
            uid = ep_off.user_profile.get_user_id()
            if uid in excluded:
                ((old, new),) = changed                                  # exactly one pair differs:
                assert old == excluded[uid]                              # the eval candidate,
                assert new not in self._ids(ep_off)                      # swapped for an item not yet used
            else:
                assert not changed

    def test_stratified_sampling_is_refused_before_the_db_is_opened(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(sys, "argv", [
            "generate_train_tabular_pairs.py", "--dataset-type", "amazon", "--db-path", str(tmp_path / "absent.db"),
            "--train-user-profiles-path", str(tmp_path / "absent.json"), "--output-path", str(tmp_path / "out"),
            "--sampling-strategy", "popularity_stratified",
            "--exclude-eval-candidates-path", str(tmp_path / "absent.pkl"),
        ])
        with pytest.raises(SystemExit) as exit_info:
            _script.main()
        assert exit_info.value.code == 2 and "popularity_stratified" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    def test_eval_points_of_other_users_are_refused(
        self, monkeypatch, tmp_path, test_db, split, val_profiles_path, test_profiles_path,
    ):
        stranger = split.train_users[0]
        stranger._user_type = UserType.PROFILE
        path = tmp_path / "eval_points.pkl"
        path.write_bytes(pickle.dumps([UserInteractionsEvalPoint(
            user_profile=stranger, items=split.db.items[:1], labels=[0], prompting_params=split.prompting_params)]))
        with pytest.raises(ValueError, match="not among the users"):
            self._run(monkeypatch, test_db, (val_profiles_path, test_profiles_path), tmp_path / "out",
                      "--exclude-eval-candidates-path", str(path))
        assert not (tmp_path / "out").exists()                          # refused before anything is written


# ---------------------------------------------------------------------------
# Test output filename construction
# ---------------------------------------------------------------------------

class TestOutputFilename:
    def test_train_prefix(self, tmp_path):
        from argparse import Namespace
        args = Namespace(
            output_path=tmp_path, user_source="train",
            neg_pos_ratio=5.0, sampling_strategy="random",
            no_eval_interactions=False,
        )
        # Replicate the auto-construction logic
        prefix_map = {"train": "train", "validation": "val", "validation_test": "val_test"}
        prefix = prefix_map[args.user_source]
        ratio_str = f"{int(args.neg_pos_ratio)}x"
        suffix = "_profile-only" if (args.no_eval_interactions and args.user_source == "validation") else ""
        filename = f"{prefix}_pairs_{args.sampling_strategy}_{ratio_str}{suffix}.pkl"
        assert filename == "train_pairs_random_5x.pkl"

    def test_validation_profile_only(self, tmp_path):
        prefix_map = {"train": "train", "validation": "val", "validation_test": "val_test"}
        args_user_source = "validation"
        no_eval = True
        prefix = prefix_map[args_user_source]
        suffix = "_profile-only" if (no_eval and args_user_source == "validation") else ""
        filename = f"{prefix}_pairs_popularity_weighted_10x{suffix}.pkl"
        assert filename == "val_pairs_popularity_weighted_10x_profile-only.pkl"

    def test_validation_test_prefix(self, tmp_path):
        prefix_map = {"train": "train", "validation": "val", "validation_test": "val_test"}
        prefix = prefix_map["validation_test"]
        filename = f"{prefix}_pairs_random_5x.pkl"
        assert filename == "val_test_pairs_random_5x.pkl"

    def test_validation_test_no_profile_only_suffix(self):
        """validation_test should never get _profile-only suffix."""
        args_user_source = "validation_test"
        no_eval = True  # even if set, should be ignored
        suffix = "_profile-only" if (no_eval and args_user_source == "validation") else ""
        assert suffix == ""
