"""Checks against a downloaded copy of the benchmark: PREFS_BENCH_DATA=<folder> pytest tests/test_benchmark.py"""
import json
import os

import pandas as pd
import pytest

from prefs_bench.benchmark import PAIR, Benchmark

DATA = os.environ.get("PREFS_BENCH_DATA")
pytestmark = pytest.mark.skipif(not DATA, reason="set PREFS_BENCH_DATA to a copy of the benchmark")


@pytest.fixture(scope="module")
def bench():
    return Benchmark(DATA)


def test_published_rows_are_reproduced(bench):
    """The stored GPT-6 Luna scores give the published metrics, on the users that max_users=100 selects."""
    published = json.loads((bench.root / "reference_results.json").read_text())["text_gpt-6-luna_hub"]["results"]
    for dataset in bench.datasets:
        candidates = bench.candidates(dataset, "test", 100)
        luna = pd.read_parquet(bench.root / "predictions" / dataset / "luna_hub.parquet")
        scores = candidates[PAIR].merge(luna, on=PAIR, how="left").score
        assert len(luna) == len(candidates) and bench.metrics(candidates, scores) == published[dataset]["test"]


def test_shards_cover_every_pair_once_without_labels(bench):
    dataset = bench.datasets[0]
    whole, chats = bench.requests(dataset, "test")
    parts = [bench.requests(dataset, "test", shard=(n, 3))[0] for n in range(3)]
    assert list(whole) == PAIR and len(chats) == len(whole)
    assert sorted(pd.concat(parts).itertuples(index=False)) == sorted(whole.itertuples(index=False))


def test_prompts_equal_the_published_script(bench, monkeypatch, tmp_path):
    """Run the benchmark's own text_llm.py with a recorder in place of the request, and compare what it would send."""
    for dataset in bench.datasets:
        sent = []
        monkeypatch.setattr(bench.text_llm, "chat", lambda url, model, system, prompt, **_:
                            sent.append((system, prompt)) or "[[5]]")
        bench.text_llm.main([dataset, "--run", "--base-url", "http://localhost/v1", "--model", "m", "--max-users",
                             "all", "--out", str(tmp_path / f"{dataset}.csv")])
        _, chats = bench.requests(dataset, "test")
        ours = [(system["content"], user["content"]) for system, user in chats]
        assert list(dict.fromkeys(ours)) == sent  # the script sends a repeated prompt (one pair in the test split) once
