"""Tests for the Goodreads API scorer (``GoodReadsUserItemInteractionLLMClassifier``).

- the system prompt and the user message of a scoring request;
- the classifier details and the predictions-checkpoint key;
- end to end on the tiny fixture DB (``_goodreads_fixtures.py``) with a fake API client.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from llms_for_md.classifiers.llm import GoodReadsUserItemInteractionLLMClassifier
from llms_for_md.eval_data import UserInteractionsEvalPoint, UserItemInteractionEvalPoint
from llms_for_md.generic_data import BaseItem, BaseUser, UserType
from llms_for_md.goodreads_data.prompts import (
    BOOK_USER_INTERACTION_QUESTION_TEXT,
    BOOK_USER_INTERACTION_SYSTEM_PROMPT,
)

SYSTEM_PROMPT_SHA256 = "71bb6ea6169dd581bf41d0e561c6cedd13afaa75d026c4c890dfe75ea8fc3ceb"

# prompting_params as stored in the eval points of an evaluation run
PROMPTING_PARAMS = {
    "book_max_reviews": 5, "book_show_rating": False, "data_filter_users_without_profiles": True,
    "data_label_prevalence": 0.2, "data_popularity_weighted_temperature": 1.2,
    "data_sampling_strategy": "popularity_weighted", "data_shuffle_users": True,
    "eval_min_eval_nonreview_ratings": 10, "eval_min_profile_review_len": 500, "eval_min_profile_reviews": 5,
    "item_max_reviews": 5, "item_show_rating": False, "model_max_api_rpm": 100, "model_max_api_tpm": 1000000,
    "model_temperature": 1.0, "prompt_style": "book",
}
MODEL_KWARGS = dict(batch_size=50, seed=123, max_api_rpm=100, max_api_tpm=400000, temperature=1.0)
DETAIL_KEYS = {"class_name", "model_name", "answer_regex", "system_prompt", "correct_order_bias",
               "batch_size", "seed", "inference_kwargs", "max_api_rpm"}


class _User(BaseUser):
    def __init__(self, user_id: str, text_profile: str) -> None:
        super().__init__(text_profile=text_profile, user_type=UserType.PROFILE)
        self._user_id = user_id

    def get_user_id(self) -> str:
        return self._user_id

    def get_interactions_sorted(self) -> list:
        return []

    def get_items(self) -> list:
        return []

    def describe(self, **kwargs) -> str:
        return self.text_profile or ""

    def split_interactions_on_date(self, cutoff_date: datetime) -> tuple[list, list]:
        return [], []


class _Book(BaseItem):
    """Records the describe() kwargs, so the tests see the item parameters the prompt used."""

    def __init__(self, item_id: str) -> None:
        self._item_id = item_id
        self.calls: list[dict] = []

    def get_item_id(self) -> str:
        return self._item_id

    def get_details(self) -> dict:
        return {"item_id": self.item_id}

    def describe(self, **kwargs) -> str:
        self.calls.append(kwargs)
        return f"- Title: Book {self._item_id};\n- Summary: A history of things.\n\nCommunity User Reviews:\n" \
               "- Review: ok"

    def unlink_interactions_from_users(self, users) -> None:
        return None


PROFILE = "I like long histories.\n\nI dislike thin biographies.\n\n[history, biography]"


def _item_point(item_id: str = "b1", **pp) -> UserItemInteractionEvalPoint:
    return UserItemInteractionEvalPoint(user_profile=_User("u1", PROFILE), item=_Book(item_id), label=1.0,
                                        prompting_params={**PROMPTING_PARAMS, **pp})


def _expected_message(item_id: str) -> str:
    """The user message of a book scoring request."""
    desc = f"- Title: Book {item_id};\n- Summary: A history of things.\n\nCommunity User Reviews:\n- Review: ok"
    return (f"User reading preferences:\n{PROFILE}\n\nBook description:\n{desc}\n\n"
            f"{BOOK_USER_INTERACTION_QUESTION_TEXT}\n")


def _clf(**kw) -> GoodReadsUserItemInteractionLLMClassifier:
    return GoodReadsUserItemInteractionLLMClassifier("openai/fake-model", **MODEL_KWARGS, **kw)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

class TestPrompts:
    def test_system_prompt_is_pinned(self):
        assert hashlib.sha256(BOOK_USER_INTERACTION_SYSTEM_PROMPT.encode()).hexdigest() == SYSTEM_PROMPT_SHA256

    def test_question(self):
        assert BOOK_USER_INTERACTION_QUESTION_TEXT == "How likely is it that the user will read this book next?"

    def test_user_message(self):
        pt = _item_point("b7")
        assert pt.get_X() == _expected_message("b7")
        assert pt.item.calls == [{"filter_user_id": "u1", "max_reviews": 5, "show_rating": False}]

    def test_predict_proba_sends_the_eval_point_messages(self):
        pts = [_item_point("b1"), _item_point("b2")]
        clf = _clf()
        with patch.object(clf, "complete_prompt_responses", return_value=[("8", "[[8]]"), ("2", "[[2]]")]) as m:
            proba = clf.predict_proba(pts, show_pbar=False)
        assert m.call_count == 1      # one ordering per eval point: no reversed prompts
        assert m.call_args[0][0] == [_expected_message("b1"), _expected_message("b2")]
        np.testing.assert_allclose(proba[:, 1], [0.8, 0.2], atol=1e-6)


# ---------------------------------------------------------------------------
# Classifier details and checkpoint key
# ---------------------------------------------------------------------------

class TestClassifier:
    def test_details(self):
        clf = _clf()
        assert set(clf.details) == DETAIL_KEYS
        assert clf.details["system_prompt"] == BOOK_USER_INTERACTION_SYSTEM_PROMPT
        assert clf.details["inference_kwargs"] == {"temperature": 1.0, "seed": 123}

    def test_system_prompt_cannot_be_overridden(self):
        with pytest.raises(TypeError):
            GoodReadsUserItemInteractionLLMClassifier("m", system_prompt="other")


def _mock_eval_point(user_id: str, item_ids: list[str], labels: list[int]):
    """A minimal UserInteractionsEvalPoint stand-in (as in test_predictions_checkpoint.py)."""
    items = []
    for iid in item_ids:
        item = MagicMock()
        item.get_item_id.return_value = iid
        item.item_id = iid
        items.append(item)
    user = MagicMock()
    user.get_user_id.return_value = user_id
    user.text_profile = "mock profile"
    pt = MagicMock(spec=UserInteractionsEvalPoint)
    pt.user_profile = user
    pt.items = items
    pt.labels = labels
    pt.hash.return_value = f"hash_{user_id}"
    return pt


def test_checkpoint_run_details():
    from utils.predictions_checkpoint import build_run_details

    clf = _clf()
    pts = [_mock_eval_point("u1", ["i1", "i2"], [1, 0])]
    assert build_run_details(classifier=clf, eval_points=pts) == {
        "classifier": clf.details, "n_users": 1, "user_hashes": ["hash_u1"],
        "profile_text_hashes": [hashlib.sha256(b"mock profile").hexdigest()[:16]],
    }


# ---------------------------------------------------------------------------
# End to end on the fixture DB
# ---------------------------------------------------------------------------

class _FakeAPIClient:
    """Stands in for llm_api_client.APIClient: answers "[[7]]" and keeps the request history (no network)."""

    instances: list["_FakeAPIClient"] = []

    def __init__(self, **kwargs):
        self.history: list[dict] = []
        self.details = {"max_requests_per_minute": kwargs.get("max_requests_per_minute"), "num_api_calls": 0}
        _FakeAPIClient.instances.append(self)

    def make_requests_with_retries(self, requests, **kwargs):
        out = []
        for req in requests:
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content="[[7]]"))]
            out.append(resp)
            self.history.append({"request": req, "response": {"model": "fake-snapshot"}, "content": "[[7]]"})
        self.details["num_api_calls"] += len(requests)
        return out


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    """One scoring run on the fixture DB."""
    import _goodreads_fixtures as fx

    root = tmp_path_factory.mktemp("llm_scoring")
    inputs = fx.prepare_inputs(root)
    params = {k: v for k, v in fx.EVAL_PARAMS.items() if not k.startswith("model_")}
    params["model_temperature"] = 1.0
    rdir = root / "run"
    rdir.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LLMS_FOR_MD_CACHE_ROOT", str(root / "cache"))
        with patch("llms_for_md.classifiers.llm_base.APIClient", _FakeAPIClient):
            _FakeAPIClient.instances.clear()
            stats = fx.run_eval(db_path=inputs["db_path"], results_dir=rdir, model_name="openai/fake-model",
                                eval_split="test", profiles_path=inputs["profiles_test"],
                                eval_points_path=root / "ep_test.pkl", eval_params=params)
            history = [h for c in _FakeAPIClient.instances for h in c.history]
    from utils.serialized_eval_points import SerializedEvalPoints
    sep = SerializedEvalPoints(root / "ep_test.pkl")
    assert sep.load()
    return {"dir": rdir, "stats": stats, "history": history, "eval_points": sep.data, "root": root}


class TestEndToEnd:
    def test_requests_are_the_eval_point_prompts(self, fixture_run):
        expected = [ip.get_X() for pt in fixture_run["eval_points"] for ip in pt.construct_item_wise_eval_points()]
        hist = fixture_run["history"]
        assert len(expected) > 0 and [h["request"]["messages"][1]["content"] for h in hist] == expected
        assert all(m.endswith(f"\n\n{BOOK_USER_INTERACTION_QUESTION_TEXT}\n") for m in expected)
        assert {h["request"]["messages"][0]["content"] for h in hist} == {BOOK_USER_INTERACTION_SYSTEM_PROMPT}
        assert all(set(h["request"]) == {"model", "messages", "temperature", "seed"} for h in hist)

    def test_file_names(self, fixture_run):
        names = sorted(p.name for p in fixture_run["dir"].iterdir())
        assert [n.split("_fake_model_test", 1)[1] for n in names] == [
            "_api_request_history.json", "_eval_stats.json", "_goodreads_user_interactions_eval.log",
            "_predictions.csv"]

    def test_classifier_details(self, fixture_run):
        details = fixture_run["stats"]["classifier_details"]
        assert set(details) == DETAIL_KEYS
        assert details["system_prompt"] == BOOK_USER_INTERACTION_SYSTEM_PROMPT
        saved = json.loads(next(fixture_run["dir"].glob("*_eval_stats.json")).read_text())
        assert saved["classifier_details"]["class_name"] == "GoodReadsUserItemInteractionLLMClassifier"

    def test_one_checkpoint(self, fixture_run):
        assert len(list((fixture_run["root"] / "cache" / "predictions_checkpoints").iterdir())) == 1
