"""Generation, retries and resuming, with a stand-in for vLLM."""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from prefs_bench import generate, saved
from prefs_bench.settings import InputError, Settings

PAIRS = [("u1", "a"), ("u1", "b"), ("u2", "a")]
CHATS = [[{"role": "user", "content": f"{user} {item}"}] for user, item in PAIRS]
SETTINGS = Settings(answer_after="</think>")


def parse_score(answer):
    match = re.search(r"\[\[(\d+)\]\]", answer or "")
    return int(match[1]) / 10 if match else None


class FakeLLM:
    """Finishes the queued requests last to first. `reply(content, n)` gives the n-th reply to a prompt."""

    def __init__(self, reply):
        self.reply, self.queue, self.asked, self.llm_engine, self.ids = reply, [], [], self, 0

    def enqueue_chat(self, chats, sampling, chat_template_kwargs, use_tqdm):
        ids = [str(self.ids + n) for n in range(len(chats))]
        self.ids += len(chats)
        self.queue += list(zip(ids, (chat[-1]["content"] for chat in chats)))
        return [f"{request_id}-1a2b3c4d" for request_id in ids]  # as vLLM does; its outputs lack the suffix

    def get_tokenizer(self):
        return SimpleNamespace(encode=lambda text, add_special_tokens: text.split())

    def has_unfinished_requests(self):
        return bool(self.queue)

    def step(self):
        request_id, content = self.queue.pop()
        self.asked.append(content)
        text = self.reply(content, self.asked.count(content))
        if isinstance(text, Exception):
            raise text
        reply = SimpleNamespace(text=text, finish_reason="stop", token_ids=[0] * 5)
        return [SimpleNamespace(finished=True, request_id=request_id, outputs=[reply], prompt_token_ids=[0] * 3,
                                num_cached_tokens=2)]


def planned_run(out, session=(), **changes):
    """(a run in the folder `part(out)`, its session). `session` and `changes` replace values of its run.json."""
    session = {"model_path": "org/m", "seed": 0, "engine": {}, "sampling": "T=1", **dict(session)}
    description = {"model": "m", "dataset": "d", "split": "test", "shard": "0/1", "attempts": 3, "scoring": 2,
                   **changes}
    return generate.Run(out, description, {key: session[key] for key in ("model_path", "seed", "engine")},
                        PAIRS), session


def new_run(out, session=(), **changes):
    run, session = planned_run(out, session, **changes)
    run.add_session(session)
    return run


def part(out):
    return out / "d" / "test" / "part-0-of-1"


def score(run, llm):
    run.score(llm, None, SETTINGS, PAIRS, CHATS, parse_score)
    return {(row["user_id"], row["item_id"]): row["score"] for row in generate.read_rows(run.folder / "answers.jsonl")}


@pytest.mark.parametrize("text, expected", [
    ("maybe [[10]], no </think> [[3]]", 0.3),  # a score quoted while reasoning does not count
    ("[[0]] means never, [[10]] means", None),  # cut off while reasoning
    ("x</think>I cannot say", None),
    ("I must answer after `</think>`, such as `</think>[[10]]`. Unlikely.</think>[[1]]", 0.1),  # quoted marker
    ("My answer comes after `</think>`, for example [[10]].", None),  # only a quoted marker
    ('The user said "never"</think>[[1]]', 0.1),
    ('x</think>"[[1]]"', 0.1),
])
def test_only_the_answer_is_scored(text, expected):
    assert parse_score(generate.split_reply(text, "</think>")[1]) == expected


def test_a_reply_cut_off_at_the_token_limit_has_no_score():
    """It may only mention the marker, so a number after it can still be part of the reasoning."""
    def read(finish_reason):
        reply = SimpleNamespace(text="The answer goes after </think>, like [[3]]. Wait,", finish_reason=finish_reason,
                                token_ids=[0] * 9)
        output = SimpleNamespace(outputs=[reply], prompt_token_ids=[0], num_cached_tokens=0)
        return generate.read_reply(output, "</think>", parse_score, FakeLLM(None).get_tokenizer())[0]["score"]
    assert read("length") is None and read("stop") == 0.3


def test_model_without_reasoning():
    assert generate.split_reply("[[4]]", "") == ("", "[[4]]")


def test_replies_match_their_pairs_and_failures_are_retried(tmp_path):
    values = {"u1 a": 1, "u1 b": 2, "u2 a": 3}
    llm = FakeLLM(lambda content, n: "no end" if content == "u1 b" and n < 3 else f"r</think>[[{values[content]}]]")
    assert score(new_run(tmp_path), llm) == {PAIRS[0]: 0.1, PAIRS[1]: 0.2, PAIRS[2]: 0.3}
    assert sorted(llm.asked) == ["u1 a", "u1 b", "u1 b", "u1 b", "u2 a"]


def test_reasoning_and_answer_tokens_are_separated(tmp_path):
    run = new_run(tmp_path)
    score(run, FakeLLM(lambda content, n: "r</think>so [[5]]"))
    row = generate.read_rows(part(tmp_path) / "answers.jsonl")[0]
    assert (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"], row["reasoning_tokens"]) == (3, 2, 5, 3)


def test_each_reply_is_on_disk_before_the_next(tmp_path):
    seen = []

    def reply(content, n):
        seen.append([len(generate.read_rows(part(tmp_path) / name)) for name in ("reasoning.jsonl", "answers.jsonl")])
        return "r</think>[[5]]"

    score(new_run(tmp_path), FakeLLM(reply))
    assert seen == [[0, 0], [1, 1], [2, 2]]


def test_attempts_are_limited_across_restarts(tmp_path):
    llm = FakeLLM(lambda content, n: "never ends")
    score(new_run(tmp_path), llm)
    assert len(llm.asked) == 9 and not any(new_run(tmp_path).open(pair) for pair in PAIRS)


def test_resume_after_a_crash(tmp_path):
    broken = FakeLLM(lambda content, n: RuntimeError("GPU lost") if content == "u1 a" else "r</think>[[5]]")
    with pytest.raises(RuntimeError):
        score(new_run(tmp_path), broken)
    for name in ("answers.jsonl", "reasoning.jsonl"):
        with (part(tmp_path) / name).open("a") as file:
            file.write('{"user_id": "u1", "it')  # a row cut off by the crash
    llm = FakeLLM(lambda content, n: "r</think>[[7]]")
    assert score(new_run(tmp_path), llm) == {PAIRS[0]: 0.7, PAIRS[1]: 0.5, PAIRS[2]: 0.5}
    assert llm.asked == ["u1 a"] and len(generate.read_rows(part(tmp_path) / "reasoning.jsonl")) == 3


def test_reading_never_changes_a_file_in_use(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n{"a": 2')
    assert generate.read_rows(path) == [{"a": 1}] and path.read_text().endswith('{"a": 2')


@pytest.mark.parametrize("name, changes", [
    ("model", {"model": "other"}),
    ("template", {"template": {"effort": "low"}}),
    ("benchmark_manifest_sha256", {"benchmark_manifest_sha256": "0"}),
    ("model_path", {"session": {"model_path": "other/m"}}),
    ("seed", {"session": {"seed": 1}}),
    ("engine.revision", {"session": {"engine": {"revision": "v2"}}}),
    ("effective sampling", {"session": {"sampling": "T=2"}}),
    ("model_commit", {"session": {"model_commit": "2"}}),
])
def test_other_settings_cannot_resume_a_run(tmp_path, name, changes):
    new_run(tmp_path, {"model_commit": "1"})
    for dataset in ("d", "another"):  # the datasets of a run share their settings, too
        with pytest.raises(InputError, match=f"different {name}"):
            new_run(tmp_path, **{"dataset": dataset, **changes})


@pytest.mark.parametrize("name, values", [("model_commit", ("A", "B")), ("effective sampling", ("T=1", "T=2"))])
def test_an_unknown_value_does_not_hide_a_difference(tmp_path, name, values):
    key = "sampling" if name == "effective sampling" else name
    for value in (None, values[0]):
        new_run(tmp_path, {key: value})
    with pytest.raises(InputError, match=f"different {name}"):
        new_run(tmp_path, {key: values[1]})


def test_a_run_scored_by_the_old_rule_is_not_continued(tmp_path):
    new_run(tmp_path)
    for file in tmp_path.rglob("run*.json"):  # as written before the rule was recorded
        file.write_text(json.dumps({key: value for key, value in json.loads(file.read_text()).items()
                                    if key != "scoring"}))
    with pytest.raises(InputError, match="scoring.*prefs-bench version"):
        new_run(tmp_path)


@pytest.mark.parametrize("changes", [{"dataset": "another", "session": {"seed": 1}}, {"shard": "0/2"}])
def test_two_jobs_with_other_settings_cannot_start_together(tmp_path, changes):
    """The second job passes its checks before the first has saved anything, and saves while the first is checking."""
    (first, session), (second, other) = planned_run(tmp_path), planned_run(tmp_path, **changes)
    check = first.check

    def slow_check(session):
        first.check = check
        check(session)
        second.add_session(other)
    first.check = slow_check
    with pytest.raises(InputError):
        first.add_session(session)
        first.add_session(session)
    assert len(list(tmp_path.glob("*/test/part-*/run.json"))) <= 1


def test_one_of_many_jobs_claims_a_file(tmp_path):
    for n in range(20):
        with ThreadPoolExecutor(8) as pool:
            file = tmp_path / str(n) / "run.json"
            found = list(pool.map(
                lambda job: saved.claim(file, {"job": job}) or json.loads(file.read_text()), range(8)))
        assert all(row == found[0] for row in found)
        assert [path.name for path in (tmp_path / str(n)).iterdir()] == ["run.json"]


def test_a_dataset_that_starts_during_the_check_is_accepted(tmp_path, monkeypatch):
    """Another job saves its run.json and first answer between two looks at its folder."""
    run, session = planned_run(tmp_path)
    part(tmp_path).mkdir(parents=True)
    exists = saved.Path.exists

    def slow_exists(path):
        found = exists(path)
        if path == part(tmp_path) / "run.json" and not found:
            monkeypatch.undo()
            score_one(run, session)
        return found
    monkeypatch.setattr(saved.Path, "exists", slow_exists)
    new_run(tmp_path, dataset="another")


def score_one(run, session):
    run.add_session(session)
    row = {"user_id": "u1", "item_id": "a", "attempt": 1, "score": 0.5, "answer": "[[5]]"}
    (run.folder / "answers.jsonl").write_text(json.dumps(row) + "\n")


def test_rows_of_another_shard_cannot_be_resumed(tmp_path):
    run, session = planned_run(tmp_path)
    score_one(run, session)
    file = run.folder / "answers.jsonl"
    file.write_text(file.read_text().replace('"u1"', '"u9"'))
    with pytest.raises(InputError, match="outside"):
        new_run(tmp_path)


def test_request_ids_must_be_unique(tmp_path):
    llm = FakeLLM(lambda content, n: "r</think>[[5]]")
    llm.enqueue_chat = lambda chats, *_, **__: ["0-a"] * len(chats)
    with pytest.raises(RuntimeError, match="same id"):
        score(new_run(tmp_path), llm)


def test_a_lost_request_is_an_error(tmp_path):
    llm = FakeLLM(lambda content, n: llm.queue.clear() or "r</think>[[5]]")
    with pytest.raises(RuntimeError, match="2 requests"):
        score(new_run(tmp_path), llm)


def test_another_number_of_shards_cannot_resume_a_dataset(tmp_path):
    new_run(tmp_path)
    with pytest.raises(InputError, match="shards"):
        new_run(tmp_path, shard="0/2")
    new_run(tmp_path, dataset="another", shard="0/2")


def test_other_hardware_can_resume_a_run(tmp_path):
    new_run(tmp_path, {"gpus": "2 x A", "engine": {"max_model_len": 9, "max_num_seqs": 256}})
    new_run(tmp_path, {"gpus": "8 x B", "engine": {"max_model_len": 9, "max_num_seqs": 64}})
    assert len(json.loads((part(tmp_path) / "run.json").read_text())["sessions"]) == 2


def test_sampling_mistakes_show_before_the_model_loads(monkeypatch):
    def stop(**options):
        raise TypeError("bad sampling")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1)))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **_: pytest.fail("loaded"),
                                                             SamplingParams=stop))
    with pytest.raises(TypeError, match="bad sampling"):
        generate.start_engine("m", SETTINGS, None, 0)


def test_wrong_marker_stops_early(tmp_path, monkeypatch):
    monkeypatch.setattr(generate, "MARKER_CHECK", 2)
    with pytest.raises(RuntimeError, match="answer_after"):
        score(new_run(tmp_path), FakeLLM(lambda content, n: "[[5]]"))
