import json

import pandas as pd
import pytest

from prefs_bench import results
from prefs_bench.benchmark import Benchmark
from prefs_bench.results import final_scores
from prefs_bench.settings import InputError

CANDIDATES = pd.DataFrame({"user_id": ["u", "u", "v"], "item_id": ["a", "b", "a"], "label": [1, 0, 1]})
U = [("u", "a", 1, 0.1), ("u", "b", 1, None), ("u", "b", 2, None)]  # user, item, attempt, score
V = [("v", "a", 1, None), ("v", "a", 2, 0.3)]


class Bench(Benchmark):
    """Stands in for the benchmark; its metrics are the scores."""

    def __init__(self):
        pass

    def candidates(self, dataset, split, max_users=None):
        return CANDIDATES if max_users is None else CANDIDATES[CANDIDATES.user_id.isin(["u", "v"][:max_users])]

    def manifest_sha256(self):
        return "v1"

    def metrics(self, candidates, scores):
        return {"scores": list(scores)}


def save(out, rows, dataset="d", shard="0/1", place=None, **changes):
    """Write one shard."""
    folder = out / (place or f"{dataset}/test/part-{shard.replace('/', '-of-')}")
    folder.mkdir(parents=True)
    run = {"dataset": dataset, "split": "test", "shard": shard, "attempts": 2, "benchmark_manifest_sha256": "v1",
           "sessions": [{"model_path": "m", "seed": 0, "engine": {}, "sampling": "T=1"}], **changes}
    (folder / "run.json").write_text(json.dumps(run))
    (folder / "answers.jsonl").write_text("".join(json.dumps(
        {**dict(zip(("user_id", "item_id", "attempt", "score"), row)), "finish_reason": "stop", "output_tokens": 1})
        + "\n" for row in rows))
    return folder


def evaluate(out, *datasets, max_users=None):
    return results.evaluate(Bench(), out, "test", list(datasets or ["d"]), max_users)


def answers(*rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "score"])


def test_scores_follow_the_candidate_order():
    found = final_scores(CANDIDATES, answers(("v", "a", 0.3), ("u", "b", None), ("u", "b", 0.2), ("u", "a", None),
                                             ("u", "a", None)), attempts=2)
    assert found.isna().tolist() == [True, False, False] and found[1:].tolist() == [0.2, 0.3]


def test_shards_are_combined(tmp_path):
    save(tmp_path, U, shard="0/2")
    save(tmp_path, V, shard="1/2")
    found = evaluate(tmp_path)["d"]
    assert found["scores"] == [0.1, 0.5, 0.3] and (found["requests"], found["unscored_pairs"]) == (5, 1)


@pytest.mark.parametrize("rows, message", [
    ([*U, *V, ("v", "b", 1, 0.5)], "outside"),
    ([*U, *V, ("v", "a", 3, 0.5)], "attempt 3"),  # after a score
    ([*U, ("v", "a", 1, None), ("v", "a", 1, None)], "attempt 1"),  # twice
    ([*U, ("v", "a", 2, 0.3)], "attempt 2"),  # the first is missing
    ([*U, ("v", "a", 1, 1.7)], "score 1.7"),
    ([*U, ("v", "a", 1, float("nan"))], "score nan"),
])
def test_damaged_answers_are_refused(tmp_path, rows, message):
    save(tmp_path, rows)
    with pytest.raises(InputError, match=message):
        evaluate(tmp_path)


def test_swapped_shards_are_refused(tmp_path):
    save(tmp_path, V, shard="0/2")
    save(tmp_path, U, shard="1/2")
    with pytest.raises(InputError, match="outside"):
        evaluate(tmp_path)


def test_rows_beyond_the_user_limit_are_refused(tmp_path):
    save(tmp_path, [*U, *V], max_users=1)
    with pytest.raises(InputError, match="outside"):
        evaluate(tmp_path, max_users=1)


def test_a_full_run_can_be_evaluated_on_fewer_users(tmp_path):
    save(tmp_path, [*U, *V])
    assert evaluate(tmp_path, max_users=1)["d"]["scores"] == [0.1, 0.5]


def test_every_shard_needs_a_user():
    assert Bench().pairs("d", "test", None, 2).shard.tolist() == [0, 0, 1]
    with pytest.raises(InputError, match="2 shards for 1 users"):
        Bench().pairs("d", "test", 1, 2)


def test_runs_of_the_old_scoring_rule_are_evaluated_but_not_mixed(tmp_path):
    save(tmp_path, U, shard="0/2")
    save(tmp_path, V, shard="1/2")
    assert evaluate(tmp_path)["d"]["scores"] == [0.1, 0.5, 0.3]
    save(tmp_path, [*U, *V], dataset="e", scoring=2)
    with pytest.raises(InputError, match="scoring"):
        evaluate(tmp_path)


def test_overlapping_shards_are_refused(tmp_path):
    save(tmp_path, [*U, *V], shard="0/2")
    save(tmp_path, V, shard="1/2")
    with pytest.raises(InputError, match="attempt 1"):
        evaluate(tmp_path)


@pytest.mark.parametrize("changes, message", [
    ({"shard": "0/3"}, "shards"),
    ({"shard": "1/2", "template": "low"}, "template"),
    ({"dataset": "e", "template": "low"}, "template"),  # another dataset of the same run
    ({"shard": "1/2", "sessions": [{"model_path": "m", "seed": 1, "engine": {}, "sampling": "T=1"}]}, "seed"),
    ({"place": "d/test/part-1-of-2"}, "belongs in"),
    ({"shard": "1/2", "sessions": []}, "sessions"),
])
def test_parts_of_different_runs_are_refused(tmp_path, changes, message):
    save(tmp_path, U, shard="0/2")
    save(tmp_path, V, **changes)
    with pytest.raises(InputError, match=message):
        evaluate(tmp_path)


def test_answers_without_their_settings_are_refused(tmp_path):
    folder = save(tmp_path, [*U, *V])
    (folder / "run.json").rename(folder / "moved.json")
    with pytest.raises(InputError, match="run.json"):
        evaluate(tmp_path)


def test_another_benchmark_version_is_refused(tmp_path):
    save(tmp_path, [*U, *V], benchmark_manifest_sha256="v0")
    with pytest.raises(InputError, match="version of the benchmark"):
        evaluate(tmp_path)


def test_unfinished_datasets_are_named_and_left_out(tmp_path, capsys):
    save(tmp_path, [*U, *V], dataset="done")
    save(tmp_path, U, dataset="no_pair")
    save(tmp_path, [*U, *V], dataset="no_shard", shard="0/2")
    assert list(evaluate(tmp_path, "done", "no_pair", "no_shard", "absent")) == ["done"]
    assert capsys.readouterr().out.splitlines() == ["no_pair: incomplete: 1 of 3 pairs still need an answer",
                                                    "no_shard: incomplete: shard 1/2 not started",
                                                    "absent: not started"]


def test_a_mean_over_some_datasets_is_marked():
    row = {"n_users": 1, "unscored_pairs": 0, "mean_output_tokens": 1,
           **{name: {"mean": 0.5} for name in ("ndcg@10", "auc", "mrr")}}
    assert "| Partial mean, 2 of 3 |" in results.show({"d": row, "e": row}, 3)
    assert "| Mean of 2 |" in results.show({"d": row, "e": row}, 2)
