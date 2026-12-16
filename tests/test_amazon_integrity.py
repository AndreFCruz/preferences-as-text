"""Tests for the Amazon metadata integrity guards and the eval-point file handling of the Amazon scripts.

The DuckDB JSON columns ``categories`` / ``features`` / ``description`` must be decoded into lists of strings. These
tests cover

- the detector and the load guards (``llms_for_md.amazon_data.integrity``): products whose list fields are split
  into single characters are refused when loaded from the database or from a pickle, and
- the eval-point handling of the evaluation script: explicit ``--eval-points-path``, the ambiguous-glob refusal,
  stamped pickles, the profile-match check, and the Amazon-only scope of the step-1 options.

The char-split objects are produced by a parser that does not decode JSON strings, on a DuckDB built by the real
ingestion code.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from llms_for_md.amazon_data import loader, schema  # noqa: E402
from llms_for_md.amazon_data.integrity import (  # noqa: E402
    AMAZON_PRODUCT_PARSER_VERSION,
    MalformedAmazonMetadataError,
    check_eval_points,
    check_products,
    char_split_fields,
    is_amazon_product,
    is_char_split_list,
    is_char_split_product,
    iter_products,
)
from llms_for_md.amazon_data.schema import AmazonProduct, product_factory  # noqa: E402
from llms_for_md.eval_data.candidate_sets import (  # noqa: E402
    EvalPointsList,
    eval_points_metadata,
    is_eval_points_list_file,
)

from utils.amazon_eval_points import (  # noqa: E402
    NO_EVAL_POINTS_DIR,
    AmbiguousEvalPointsError,
    check_profiles_match_eval_points,
    eval_points_dir_arg,
    resolve_eval_points_dir_arg,
    resolve_eval_points_file,
    stamp_amazon_eval_points,
)
from utils.commons_amazon import construct_eval_data_split  # noqa: E402
from utils.serialized_eval_points import SerializedEvalPoints  # noqa: E402
from utils.serialized_user_profiles import SerializedUserProfiles  # noqa: E402

REAL_DATA_DIR = Path(__file__).parent / "data" / "amazon"

EVAL_PARAMS = {
    "eval_min_profile_reviews": 3,
    "eval_min_profile_review_len": 100,
    "eval_min_eval_nonreview_ratings": 2,
}
SPLIT_KWARGS = dict(test_frac=0.3, validation_frac=0.3, eval_params=EVAL_PARAMS, seed=42, category="All Beauty")
GENERATION_KWARGS = {"filter_users_without_profiles": True, "eval_split": "test"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _undecoded_to_list(value, **_kwargs):
    """A ``_to_list`` that does not decode JSON: a JSON string becomes its characters."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except (TypeError, ValueError):
        return []


def _undecoded_to_dict(value, **_kwargs):
    """A ``_to_dict`` that does not decode JSON: a JSON string becomes ``{}``."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return {}


@contextmanager
def undecoded_parser():
    """Load products without decoding the JSON columns (and without the load guard)."""
    with patch.object(schema, "_to_list", _undecoded_to_list), \
            patch.object(schema, "_to_dict", _undecoded_to_dict), \
            patch.object(loader, "check_products", lambda *args, **kwargs: 0):
        yield


@pytest.fixture(scope="module")
def real_db(tmp_path_factory) -> Path:
    """The committed synthetic Amazon rows, ingested with the production ingestion code (JSON columns)."""
    from ingest_amazon_data import _create_tables_if_not_exist, _load_products_into_db, _load_reviews_into_db

    reviews_path = REAL_DATA_DIR / "All_Beauty.jsonl"
    meta_path = REAL_DATA_DIR / "meta_All_Beauty.jsonl"
    if not reviews_path.exists() or not meta_path.exists():
        pytest.skip("Synthetic Amazon test data not found in tests/data/amazon/")
    db_path = tmp_path_factory.mktemp("amazon_integrity") / "real_amazon.db"
    con = duckdb.connect(str(db_path))
    try:
        _create_tables_if_not_exist(con)
        _load_reviews_into_db(con, reviews_path)
        _load_products_into_db(con, meta_path)
    finally:
        con.close()
    return db_path


def _profiles_for(split) -> dict[str, dict]:
    """A profile per test user: text, tags and the profile reviews it was 'generated' from."""
    return {
        user.get_user_id(): {
            "text_profile": f"Profile text of {user.get_user_id()}.\nTags: skincare, haircare",
            "tags": ["skincare", "haircare"],
            "interactions_used_for_text_profile": [r.review_id for r in user.get_interactions_sorted()],
        }
        for user in split.test_users_profile_data
    }


def _write_profiles(directory: Path, split, profiles: dict[str, dict], model_name: str = "test/model") -> Path:
    path = SerializedUserProfiles.get_user_profiles_file_path(
        user_profiles_dir=directory, eval_data_split=split, model_name=model_name, eval_split="test",
    )
    serialized = SerializedUserProfiles(path)
    serialized.data = dict(profiles)
    serialized.save()
    return path


def _apply_profiles(split, profiles: dict[str, dict]) -> None:
    serialized = SerializedUserProfiles(Path("unused.json"))
    serialized.data = dict(profiles)
    for group in (split.test_users, split.test_users_profile_data, split.test_users_eval_data):
        serialized.apply_to_users(group)


def _build(db_path: Path, *, undecoded: bool = False, drop_users: tuple[str, ...] = ()):
    """(split, eval points, profiles) from the DB, with the undecoded or the regular parser."""
    if undecoded:
        with undecoded_parser():
            split = construct_eval_data_split(db_path=db_path, **SPLIT_KWARGS)
            split.initialize_users_split()
    else:
        split = construct_eval_data_split(db_path=db_path, **SPLIT_KWARGS)
        split.initialize_users_split()
    profiles = {uid: p for uid, p in _profiles_for(split).items() if uid not in drop_users}
    _apply_profiles(split, profiles)
    points = list(split.generate_evaluation_data_points(**GENERATION_KWARGS))
    return split, points, profiles


def _draw(points) -> list[tuple[str, list[str], list[int]]]:
    return [
        (pt.user_profile.get_user_id(), [item.get_item_id() for item in pt.items], [int(lbl) for lbl in pt.labels])
        for pt in points
    ]


def _prompts(points) -> list[str]:
    return [item_point.get_X() for pt in points for item_point in pt.construct_item_wise_eval_points()]


def _pickle_path(directory: Path, split, name: str = "some_model") -> Path:
    return directory / (
        f"eval-points_amazon_all_beauty_{name}_test_seed-42_n-users-4_split-{split.hash()}_"
        f"{split.generation_hash(**GENERATION_KWARGS)}.pkl"
    )


def _char_split_product(asin: str = "B00G") -> AmazonProduct:
    return AmazonProduct(
        parent_asin=asin, title="Greatest Hits", main_category="Digital Music", store="Epic", price="22.11",
        average_rating=4.6, rating_number=321,
        categories=list('["CDs & Vinyl","R&B"]'), features=list("[]"),
        description=list('["London native."]'), details={},
    )


def _clean_product(asin: str = "B00G") -> AmazonProduct:
    return product_factory({
        "parent_asin": asin, "title": "Greatest Hits", "main_category": "Digital Music", "store": "Epic",
        "price": "22.11", "average_rating": 4.6, "rating_number": 321,
        "categories": '["CDs & Vinyl","R&B"]', "features": "[]", "description": '["London native."]',
        "details": '{"Brand":"Sony"}', "bought_together": None,
    })


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class TestDetector:
    @pytest.mark.parametrize("value", [
        list('["CDs & Vinyl","Rock"]'),
        list("[]"),
        list('["a"]'),
        list("plain text that was split"),
    ])
    def test_char_split_lists(self, value):
        assert is_char_split_list(value)

    @pytest.mark.parametrize("value", [
        [],
        ["CDs & Vinyl", "Rock"],
        ["a"],
        ["a", "b", "c"],                       # short list of one-letter items, not bracketed
        ["[", "x"],                            # starts like JSON but does not end with ']'
        ["1", "2", "3", "4", "5", "6", "7"],   # seven one-character items: below the length rule
        ["ab", "c", "d", "e", "f", "g", "h", "i", "j"],
        None,
        "[]",
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
    ])
    def test_clean_values(self, value):
        assert not is_char_split_list(value)

    def test_product_level(self):
        char_split, clean = _char_split_product(), _clean_product()
        assert is_char_split_product(char_split)
        assert char_split_fields(char_split) == ["categories", "features", "description"]
        assert not is_char_split_product(clean) and char_split_fields(clean) == []
        assert is_amazon_product(clean) and not is_amazon_product(MagicMock())

    def test_parser_version(self):
        assert AMAZON_PRODUCT_PARSER_VERSION == 3


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

class TestGuards:
    def test_check_products(self):
        assert check_products([_clean_product("A"), _clean_product("B")]) == 2
        with pytest.raises(MalformedAmazonMetadataError, match="1 of 2"):
            check_products([_clean_product("A"), _char_split_product("B")])

    def test_check_eval_points_ignores_other_datasets(self):
        point = MagicMock()
        point.items = [MagicMock(), MagicMock()]
        summary = check_eval_points([point], source="goodreads.pkl")
        assert summary["n_products"] == 0 and summary["n_char_split"] == 0

    def test_check_eval_points_tolerates_objects_that_are_not_eval_points(self):
        """Loaders of other datasets pass whatever their pickles hold (dicts, strings, numbers)."""
        summary = check_eval_points([{"user_id": "user_1"}, "text", 3, None, ["a", "b"]], source="other.pkl")
        assert summary["n_products"] == 0

    def test_check_eval_points_refuses_char_split(self):
        point = MagicMock()
        point.items = [_char_split_product("A"), _clean_product("B")]
        point.item = None
        point.user_profile = MagicMock(_products_map={"C": _char_split_product("C")})
        with pytest.raises(MalformedAmazonMetadataError) as excinfo:
            check_eval_points([point], source="old.pkl")
        message = str(excinfo.value)
        assert "2 of 3" in message and "old.pkl" in message

    def test_iter_products_deduplicates_shared_objects(self):
        shared = _clean_product("A")
        p1, p2 = MagicMock(), MagicMock()
        p1.items, p1.item, p1.user_profile = [shared, _clean_product("B")], None, None
        p2.items, p2.item, p2.user_profile = [shared], None, MagicMock(_products_map={"A": shared})
        assert len(list(iter_products([p1, p2]))) == 2


# ---------------------------------------------------------------------------
# Synthetic data: undecoded vs regular generation, loading
# ---------------------------------------------------------------------------

class TestDrawAndLoading:
    def test_undecoded_generation_same_draw_but_char_split(self, real_db: Path):
        """The parser changes the item text only: users, candidates, labels and hashes are identical."""
        split_old, old, _ = _build(real_db, undecoded=True)
        split_new, new, _ = _build(real_db)
        assert len(new) > 0
        assert _draw(old) == _draw(new)
        assert split_old.hash() == split_new.hash()
        assert split_old.generation_hash(**GENERATION_KWARGS) == split_new.generation_hash(**GENERATION_KWARGS)

        old_products, new_products = list(iter_products(old)), list(iter_products(new))
        assert len(old_products) == len(new_products) > 0
        assert all(is_char_split_product(p) for p in old_products)
        assert not any(is_char_split_product(p) for p in new_products)
        assert all(p.details == {} for p in old_products) and any(p.details for p in new_products)
        assert _prompts(old) != _prompts(new)

    def test_dropping_one_profile_user_redraws_the_others(self, real_db: Path):
        """One profiled user less re-samples other users' candidates."""
        _, full, _ = _build(real_db)
        dropped = full[0].user_profile.get_user_id()
        _, reduced, _ = _build(real_db, drop_users=(dropped,))
        assert {uid for uid, _, _ in _draw(reduced)} == {uid for uid, _, _ in _draw(full)} - {dropped}
        full_by_user = {uid: (items, labels) for uid, items, labels in _draw(full)}
        changed = [uid for uid, items, labels in _draw(reduced) if full_by_user[uid] != (items, labels)]
        assert changed, "dropping a profiled user left every other user's candidates unchanged"

    def test_char_split_eval_points_pickle_is_refused(self, real_db: Path, tmp_path: Path):
        split, old, _ = _build(real_db, undecoded=True)
        path = _pickle_path(tmp_path, split)
        path.write_bytes(pickle.dumps(old))  # a plain list

        serialized = SerializedEvalPoints(path)
        with pytest.raises(MalformedAmazonMetadataError, match=path.name):
            serialized.load(validate_against_eval_data_split=split,
                            validate_against_generation_params=GENERATION_KWARGS)

    def test_char_split_pairs_pickle_is_refused(self, real_db: Path, tmp_path: Path):
        from llms_for_md.classifiers.supervised_tabular import SupervisedTabularClassifier

        _, old, _ = _build(real_db, undecoded=True)
        path = tmp_path / "val_pairs_popularity_weighted_5x.pkl"
        with open(path, "wb") as fh:
            pickle.dump(old, fh)
        classifier = object.__new__(SupervisedTabularClassifier)
        classifier._train_eval_points_path = path
        classifier._logger = MagicMock()

        with pytest.raises(MalformedAmazonMetadataError):
            classifier._load_train_eval_points()

    def test_clean_pickle_loads(self, real_db: Path, tmp_path: Path):
        split, new, _ = _build(real_db)
        path = _pickle_path(tmp_path, split, name="unstamped")
        path.write_bytes(pickle.dumps(new))
        serialized = SerializedEvalPoints(path)
        assert serialized.load(validate_against_eval_data_split=split,
                               validate_against_generation_params=GENERATION_KWARGS)
        assert len(serialized.data) == len(new)


# ---------------------------------------------------------------------------
# Stamped pickles, the glob, explicit paths
# ---------------------------------------------------------------------------

class TestStampedEvalPoints:
    def test_round_trip(self, real_db: Path, tmp_path: Path):
        split, new, _ = _build(real_db)
        stamped = stamp_amazon_eval_points(
            new, eval_data_split=split, generation_params=GENERATION_KWARGS, eval_split="test", builder="test",
        )
        path = _pickle_path(tmp_path, split, name="stamped")
        SerializedEvalPoints(path).save(stamped, overwrite=False)
        assert is_eval_points_list_file(path)
        with pytest.raises(FileExistsError):
            SerializedEvalPoints(path).save(stamped, overwrite=False)

        loaded = SerializedEvalPoints(path)
        assert loaded.load(validate_against_eval_data_split=split,
                           validate_against_generation_params=GENERATION_KWARGS, strict=True)
        meta = eval_points_metadata(loaded.data)
        assert meta["amazon_product_parser_version"] == 3
        assert meta["builder"] == "test" and meta["candidate_set"] == "P" and meta["eval_split"] == "test"
        assert meta["generation_hash"] == split.generation_hash(**GENERATION_KWARGS)
        assert meta["split_hash"] == split.hash() and meta["db_hash"] == split.db.hash()
        assert _draw(loaded.data) == _draw(new)
        json.dumps(meta)  # must be JSON-serialisable (it is copied into eval_stats)

    def test_metadata_survives_pickling(self):
        points = EvalPointsList([1, 2, 3], {"generation_hash": "abcd1234", "builder": "test"})
        back = pickle.loads(pickle.dumps(points))
        assert list(back) == [1, 2, 3] and back.metadata == points.metadata
        assert eval_points_metadata(back) == {"generation_hash": "abcd1234", "builder": "test"}
        assert eval_points_metadata([1, 2]) is None
        assert eval_points_metadata(EvalPointsList([1, 2])) is None  # no generation hash: not self-describing

    def test_stamped_pickle_rejects_other_generation_params(self, real_db: Path, tmp_path: Path):
        split, new, _ = _build(real_db)
        stamped = stamp_amazon_eval_points(
            new, eval_data_split=split, generation_params=GENERATION_KWARGS, eval_split="test", builder="test",
        )
        path = _pickle_path(tmp_path, split, name="stamped")
        SerializedEvalPoints(path).save(stamped, overwrite=False)
        other = dict(GENERATION_KWARGS, label_prevalence=0.5)
        with pytest.raises(ValueError):
            SerializedEvalPoints(path).load(validate_against_eval_data_split=split,
                                            validate_against_generation_params=other, strict=True)


class TestEvalPointsGlob:
    SPLIT, GEN = "aaaa1111", "bbbb2222"

    def _file(self, directory: Path, name: str, *, stamped: bool) -> Path:
        path = directory / f"eval-points_amazon_x_{name}_test_seed-1_n-users-1_split-{self.SPLIT}_{self.GEN}.pkl"
        payload = EvalPointsList([1], metadata={"generation_hash": self.GEN}) if stamped else [1]
        path.write_bytes(pickle.dumps(payload))
        return path

    def _resolve(self, directory: Path):
        return resolve_eval_points_file(directory, split_hash=self.SPLIT, generation_hash=self.GEN)

    def test_no_match(self, tmp_path: Path):
        (tmp_path / f"eval-points_amazon_x_m_test_seed-1_n-users-1_split-{self.SPLIT}_ffff0000.pkl").write_bytes(b"")
        assert self._resolve(tmp_path) is None

    def test_single_match(self, tmp_path: Path):
        for stamped in (False, True):
            directory = tmp_path / str(stamped)
            directory.mkdir()
            path = self._file(directory, "model", stamped=stamped)
            assert self._resolve(directory) == path

    def test_several_unstamped_take_the_last_file(self, tmp_path: Path, caplog):
        """A directory with only unstamped files: the lexicographically last file is taken."""
        self._file(tmp_path, "random_baseline", stamped=False)
        last = self._file(tmp_path, "review_count_baseline", stamped=False)
        with caplog.at_level("WARNING"):
            assert self._resolve(tmp_path) == last
        assert any("lexicographically last" in rec.getMessage() for rec in caplog.records)

    def test_several_with_a_stamped_file_is_ambiguous(self, tmp_path: Path):
        self._file(tmp_path, "azure_gpt_5", stamped=False)
        self._file(tmp_path, "bifrost_gpt_5", stamped=True)
        with pytest.raises(AmbiguousEvalPointsError, match="--eval-points-path"):
            self._resolve(tmp_path)

    def test_dir_argument(self):
        assert eval_points_dir_arg("none") == NO_EVAL_POINTS_DIR == eval_points_dir_arg("NONE")
        assert eval_points_dir_arg("/x/y") == Path("/x/y")
        default = Path("/default")
        assert resolve_eval_points_dir_arg(None, default) == default
        assert resolve_eval_points_dir_arg(NO_EVAL_POINTS_DIR, default) is None
        assert resolve_eval_points_dir_arg(Path("/x"), default) == Path("/x")


class TestProfilesMatchEvalPoints:
    def test_identical_profiles_pass(self, real_db: Path):
        _, points, profiles = _build(real_db)
        assert check_profiles_match_eval_points(points, profiles, strict=True) == {"missing": [], "differing": []}

    def test_missing_user(self, real_db: Path, caplog):
        _, points, profiles = _build(real_db)
        gone = points[0].user_profile.get_user_id()
        reduced = {uid: p for uid, p in profiles.items() if uid != gone}
        with pytest.raises(ValueError, match="no profile text"):
            check_profiles_match_eval_points(points, reduced, strict=True)
        with caplog.at_level("WARNING"):
            result = check_profiles_match_eval_points(points, reduced, strict=False)
        assert result["missing"] == [gone] and caplog.records

    def test_different_text(self, real_db: Path):
        _, points, profiles = _build(real_db)
        changed = points[1].user_profile.get_user_id()
        other = {uid: dict(p) for uid, p in profiles.items()}
        other[changed]["text_profile"] = "A regenerated profile."
        with pytest.raises(ValueError, match="different text"):
            check_profiles_match_eval_points(points, other, strict=True)
        assert check_profiles_match_eval_points(points, other, strict=False)["differing"] == [changed]

    def test_empty_embedded_text_is_filled_from_the_json(self, real_db: Path):
        _, points, profiles = _build(real_db)
        points[0].user_profile._text_profile = None
        assert check_profiles_match_eval_points(points, profiles, strict=True) == {"missing": [], "differing": []}


# ---------------------------------------------------------------------------
# The eval script end to end (non-LLM baseline)
# ---------------------------------------------------------------------------

class TestRunEvaluationEvalPoints:
    MODEL = "random_baseline"

    def _run(self, real_db: Path, results_dir: Path, profiles_path: Path, model_params=None, **kwargs):
        from run_amazon_interactions_eval import run_evaluation

        results_dir.mkdir(parents=True, exist_ok=True)
        return run_evaluation(
            model_name=self.MODEL, db_path=real_db, n_eval_users=None, test_frac=0.3, validation_frac=0.3,
            eval_split="test", results_dir=results_dir, user_profiles_path=profiles_path, batch_size=10, seed=42,
            eval_params={**EVAL_PARAMS, "data_filter_users_without_profiles": True, **(model_params or {})},
            category="All Beauty", **kwargs,
        )

    def test_model_seed_changes_the_classifier_seed_only(self, real_db: Path, tmp_path: Path, setup):
        _, _, profiles_path = setup
        default = self._run(real_db, tmp_path / "r1", profiles_path, eval_points_dir=None)
        other = self._run(real_db, tmp_path / "r2", profiles_path, eval_points_dir=None, model_params={"model_seed": 7})
        assert (default["classifier_details"]["seed"], other["classifier_details"]["seed"]) == (42, 7)
        assert default["data_details"]["seed"] == other["data_details"]["seed"] == 42
        for key in ("user_ids_hash", "item_ids_hash", "interaction_ids_hash", "n_eval_samples"):
            assert default["data_details"][key] == other["data_details"][key]

    def test_model_seed_is_refused_for_an_llm(self, real_db: Path, tmp_path: Path, setup, monkeypatch):
        _, _, profiles_path = setup
        monkeypatch.setattr(self, "MODEL", "azure/gpt-5")
        with pytest.raises(ValueError, match="takes no fit seed"):
            self._run(real_db, tmp_path / "r", profiles_path, eval_points_dir=None, model_params={"model_seed": 7})

    @pytest.fixture
    def setup(self, real_db: Path, tmp_path: Path):
        split, points, profiles = _build(real_db)
        profiles_path = _write_profiles(tmp_path / "profiles", split, profiles)
        return split, points, profiles_path

    def test_generate_into_dir_then_reload(self, real_db: Path, tmp_path: Path, setup):
        split, points, profiles_path = setup
        eval_points_dir = tmp_path / "eval_points"
        first = self._run(real_db, tmp_path / "r1", profiles_path, eval_points_dir=eval_points_dir)
        files = sorted(eval_points_dir.glob("*.pkl"))
        assert len(files) == 1 and is_eval_points_list_file(files[0])
        assert first["eval_points"]["loaded_from_disk"] is False and first["eval_points"]["stamped"] is True
        assert first["eval_points"]["metadata"]["amazon_product_parser_version"] == 3
        assert first["eval_points_path"] == files[0].as_posix()

        second = self._run(real_db, tmp_path / "r2", profiles_path, eval_points_dir=eval_points_dir)
        assert second["eval_points"]["loaded_from_disk"] is True
        assert second["eval_points"]["file"] == files[0].as_posix()
        assert len(second["eval_points"]["sha256"]) == 64
        assert sorted(eval_points_dir.glob("*.pkl")) == files  # nothing new written

        by_path = self._run(real_db, tmp_path / "r3", profiles_path, eval_points_path=files[0])
        assert by_path["eval_points"]["file"] == files[0].as_posix()
        assert by_path["data_details"]["n_eval_samples"] == second["data_details"]["n_eval_samples"]
        saved = json.loads(Path(by_path["eval_stats_path"]).read_text())
        assert saved["eval_points"]["sha256"] == second["eval_points"]["sha256"]

    def test_no_dir_never_writes(self, real_db: Path, tmp_path: Path, setup):
        _, _, profiles_path = setup
        stats = self._run(real_db, tmp_path / "r", profiles_path, eval_points_dir=None)
        assert stats["eval_points"]["file"] is None and stats["eval_points_path"] is None

    def test_path_and_dir_are_exclusive(self, real_db: Path, tmp_path: Path, setup):
        _, _, profiles_path = setup
        with pytest.raises(ValueError, match="either eval_points_path"):
            self._run(real_db, tmp_path / "r", profiles_path, eval_points_dir=tmp_path,
                      eval_points_path=tmp_path / "x.pkl")

    def test_missing_path_never_generates(self, real_db: Path, tmp_path: Path, setup):
        _, _, profiles_path = setup
        with pytest.raises(FileNotFoundError):
            self._run(real_db, tmp_path / "r", profiles_path, eval_points_path=tmp_path / "absent.pkl")
        assert not list(tmp_path.glob("*.pkl"))

    def test_path_with_wrong_hash_is_refused(self, real_db: Path, tmp_path: Path, setup):
        split, points, profiles_path = setup
        path = tmp_path / f"eval-points_amazon_x_m_test_seed-42_n-users-4_split-{split.hash()}_00000000.pkl"
        path.write_bytes(pickle.dumps(points))
        with pytest.raises(ValueError, match="[Hh]ash"):
            self._run(real_db, tmp_path / "r", profiles_path, eval_points_path=path)

    def test_char_split_pickle_is_refused(self, real_db: Path, tmp_path: Path, setup):
        split, _, profiles_path = setup
        _, old, _ = _build(real_db, undecoded=True)
        points_dir = tmp_path / "char_split_eval_points"
        points_dir.mkdir()
        path = _pickle_path(points_dir, split)
        path.write_bytes(pickle.dumps(old))

        # Both the glob route and the explicit path refuse it.
        with pytest.raises(MalformedAmazonMetadataError):
            self._run(real_db, tmp_path / "r1", profiles_path, eval_points_dir=points_dir)
        with pytest.raises(MalformedAmazonMetadataError):
            self._run(real_db, tmp_path / "r2", profiles_path, eval_points_path=path)
        assert sorted(points_dir.iterdir()) == [path]  # and nothing was regenerated next to it

    def test_ambiguous_dir_is_refused(self, real_db: Path, tmp_path: Path, setup):
        split, points, profiles_path = setup
        eval_points_dir = tmp_path / "mixed"
        eval_points_dir.mkdir()
        _pickle_path(eval_points_dir, split, name="azure_gpt_5").write_bytes(pickle.dumps(points))
        stamped = stamp_amazon_eval_points(
            points, eval_data_split=split, generation_params=GENERATION_KWARGS, eval_split="test", builder="test",
        )
        SerializedEvalPoints(_pickle_path(eval_points_dir, split, name="bifrost_gpt_5")).save(stamped)
        with pytest.raises(AmbiguousEvalPointsError):
            self._run(real_db, tmp_path / "r", profiles_path, eval_points_dir=eval_points_dir)


# ---------------------------------------------------------------------------
# Scope: the shared step-1 helper is unchanged for other datasets
# ---------------------------------------------------------------------------

class TestStepOneHelperScope:
    def _call(self, tmp_path: Path, **kwargs):
        from utils import user_profile_generation as upg

        split = MagicMock()
        split.generate_evaluation_data_points.return_value = iter(["p1", "p2"])
        with patch.object(upg, "SerializedEvalPoints") as serialized_cls:
            serialized_cls.get_eval_points_file_path.return_value = tmp_path / "eval-points.pkl"
            result = upg.generate_eval_points_if_requested(
                eval_points_dir=tmp_path, eval_split="test", eval_data_split=split,
                eval_params={"data_label_prevalence": 0.2}, serialized_profiles=MagicMock(),
                model_name="m", **kwargs,
            )
        return result, serialized_cls.return_value.save

    def test_default_call_is_unchanged(self, tmp_path: Path):
        """Callers of other datasets pass neither argument: a plain list is saved."""
        result, save = self._call(tmp_path)
        assert result == ["p1", "p2"] and type(result) is list
        save.assert_called_once_with(["p1", "p2"])

    def test_amazon_opt_in(self, tmp_path: Path):
        seen = {}

        def stamp(points, generation_params):
            seen.update(generation_params)
            return EvalPointsList(points, metadata={"generation_hash": "x"})

        result, save = self._call(tmp_path, stamp_points=stamp, overwrite=False)
        assert isinstance(result, EvalPointsList) and list(result) == ["p1", "p2"]
        assert seen == {"label_prevalence": 0.2, "filter_users_without_profiles": True, "eval_split": "test"}
        save.assert_called_once_with(result, overwrite=False)

    def test_no_dir_generates_nothing(self, tmp_path: Path):
        from utils import user_profile_generation as upg

        split = MagicMock()
        assert upg.generate_eval_points_if_requested(
            eval_points_dir=None, eval_split="test", eval_data_split=split, eval_params={},
            serialized_profiles=MagicMock(), model_name="m",
        ) is None
        split.generate_evaluation_data_points.assert_not_called()


class TestPairsSidecar:
    def test_sidecar_records_profiles_and_parser_version(self, tmp_path: Path):
        import generate_train_tabular_pairs as gen

        profiles = tmp_path / "val_profiles.json"
        profiles.write_text("{}")
        args = argparse.Namespace(
            output_path=tmp_path / "val_pairs_popularity_weighted_5x.pkl", train_user_profiles_path=profiles,
            test_user_profiles_path=None, category="Movies & TV", user_source="validation",
            sampling_strategy="popularity_weighted", neg_pos_ratio=5.0, seed=123,
        )
        sidecar = gen._write_amazon_pairs_sidecar(args, n_eval_points=7)
        meta = json.loads(sidecar.read_text())
        assert sidecar.name == "val_pairs_popularity_weighted_5x.pkl.meta.json"
        assert meta["amazon_product_parser_version"] == 3 and meta["n_eval_points"] == 7
        assert set(meta["profiles"]) == {"train_user_profiles_path"}
        assert len(meta["profiles"]["train_user_profiles_path"]["sha256"]) == 64

    def test_overwrite_flag_exists_and_defaults_off(self):
        import generate_train_tabular_pairs as gen

        parser = gen._setup_arg_parser()
        base = ["--dataset-type", "amazon", "--db-path", "x", "--train-user-profiles-path", "p", "--output-path", "o"]
        assert parser.parse_args(base).overwrite is False
        assert parser.parse_args(base + ["--overwrite"]).overwrite is True


    def test_repeated_eval_parameters(self):
        import generate_train_tabular_pairs as gen

        args = gen._setup_arg_parser().parse_args([
            "--dataset-type", "amazon", "--db-path", "db", "--train-user-profiles-path", "p",
            "--output-path", "o", "--eval-params", "a=3", "--eval-params", "b=False", "c=0.25",
        ])
        assert gen._parse_eval_params(args.eval_param_pairs) == {"a": 3, "b": False, "c": 0.25}
