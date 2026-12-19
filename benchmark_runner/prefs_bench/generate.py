"""Generate answers with vLLM and save each one as soon as it finishes.

One folder per dataset, split and shard holds `run.json` (what was run), `answers.jsonl` (one row per request) and
`reasoning.jsonl` (the reasoning text of each request). Running the same command again resumes from these files.
"""
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path

from .saved import Attempts, check_one_run, claim, load_runs, read_rows
from .settings import InputError, Settings

PROGRESS_S = 60  # seconds between progress lines
SCORING = 2  # version of the rule in split_reply and read_reply; raise it with every change, so that no run mixes rules
MARKER_CHECK = 200  # stop if none of the first requests reaches an answer


def cut_incomplete_line(path: Path) -> None:
    """Remove the partial last line that a killed job leaves behind. Only for a file nobody else writes to."""
    if path.exists():
        os.truncate(path, path.read_bytes().rfind(b"\n") + 1)


def split_reply(text: str, marker: str) -> tuple[str, str | None]:
    """(reasoning, answer). Without the marker there is no answer: a score quoted while reasoning must not count.
    Some models mention it while reasoning, so the last one counts, and none that stands directly between quotes."""
    if not marker:
        return "", text
    quote, escaped = "[`\"'“”‘’]", re.escape(marker)
    found = list(re.finditer(f"(?<!{quote}){escaped}|{escaped}(?!{quote})", text))
    return (text[:found[-1].start()], text[found[-1].end():]) if found else (text, None)


def count_tokens(tokenizer, text: str | None) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False)) if text else 0


def start_engine(model: str, settings: Settings, gpus: int | None, seed: int):
    """(engine, sampling parameters, what run.json keeps of them). Sampling: the model's generation config, then the
    settings."""
    try:
        import torch
        from vllm import LLM, SamplingParams
    except ModuleNotFoundError as error:
        raise InputError(f"{error}; install the package with vLLM: pip install '.[vllm]'") from error
    SamplingParams(**settings.sampling)  # shows a mistake before the slow loading
    gpus = gpus or torch.cuda.device_count()
    llm = LLM(model=model, tensor_parallel_size=gpus, seed=seed, **settings.engine)
    defaults = llm.model_config.get_diff_sampling_param()
    # End-of-reasoning markers are special tokens in some models, so the reply must keep them.
    sampling = SamplingParams(**(defaults | settings.sampling), skip_special_tokens=False)
    return llm, sampling, {"gpus": f"{gpus} x {torch.cuda.get_device_name(0)}", "sampling": repr(sampling),
                           "model_commit": getattr(llm.model_config.hf_config, "_commit_hash", None)}  # Hub ids only


def read_reply(output, marker: str, parse_score, tokenizer) -> tuple[dict, str]:
    """(what answers.jsonl keeps of a finished request, its reasoning). A reply cut off at the token limit gets no
    score: what follows its last marker may still be reasoning."""
    reply = output.outputs[0]
    reasoning, answer = split_reply(reply.text, marker)
    tokens = len(reply.token_ids)  # reasoning and answer
    score = parse_score(answer) if reply.finish_reason == "stop" else None
    return dict(score=score, answer=answer, finish_reason=reply.finish_reason,
                prompt_tokens=len(output.prompt_token_ids), cached_tokens=output.num_cached_tokens,
                output_tokens=tokens, reasoning_tokens=tokens - count_tokens(tokenizer, answer)), reasoning


class Run:
    """The saved state of one dataset, split and shard."""

    def __init__(self, out: Path, description: dict, session: dict, pairs: list[tuple]):
        """`description` and `session`: the content of run.json, as far as it is known before the model is loaded."""
        self.out, self.description, self.answered = out, description, False
        split = out / description["dataset"] / description["split"]
        self.folder = split / f"part-{description['shard'].replace('/', '-of-')}"
        self.claims = [out / f"run-{description['split']}.json", split / "run.json"]
        saved = self.check(session)
        self.sessions = saved[self.folder]["sessions"] if self.folder in saved else []
        self.attempts = Attempts(description["attempts"])
        self.open = self.attempts.open
        for row in read_rows(self.folder / "answers.jsonl"):
            self._count(row)
        if foreign := len(self.attempts.tries.keys() - set(pairs)):
            raise InputError(f"{self.folder} has answers for {foreign} pairs outside its shard or user limit")

    def check(self, session: dict) -> dict[Path, dict]:
        """The saved runs under `out`, refused if this session does not belong to them."""
        claimed = [json.loads(file.read_text()) for file in self.claims if file.exists()]
        saved = load_runs(self.out, self.description["split"])
        check_one_run(self.out, [*claimed, *saved.values(), {**self.description, "sessions": [session]}])
        return saved

    def _count(self, row: dict) -> None:
        self.attempts.add(row)
        self.answered |= row["answer"] is not None

    def add_session(self, session: dict) -> None:
        """Save the session. Jobs may start together: the first one claims the settings of the whole run, then of its
        dataset, and the others compare theirs before they ask for anything."""
        for file in self.claims:
            claim(file, {**self.description, "sessions": [session]})
            self.check(session)
        self.sessions.append(session)
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / "run.json"
        temporary = file.with_suffix(".tmp")
        temporary.write_text(json.dumps({**self.description, "sessions": self.sessions}, indent=1) + "\n")
        temporary.replace(file)

    def score(self, llm, sampling, settings: Settings, pairs: list[tuple], chats: list, parse_score) -> None:
        """Queue every open pair at once, save each reply when it finishes, and ask again at once if it has no score.
        Long replies therefore never hold up the others."""
        tokenizer = llm.get_tokenizer()
        waiting = {}  # request id: position of the pair

        def ask(positions: list[int]) -> None:
            ids = llm.enqueue_chat([chats[n] for n in positions], sampling, chat_template_kwargs=settings.template,
                                   use_tqdm=False)
            # vLLM returns "<id>-<random suffix>" here, while the outputs carry "<id>".
            new = dict(zip((request_id.partition("-")[0] for request_id in ids), positions, strict=True))
            if len(new) < len(positions) or new.keys() & waiting.keys():
                raise RuntimeError("vLLM gave two requests the same id")
            waiting.update(new)

        paths = self.folder / "answers.jsonl", self.folder / "reasoning.jsonl"
        for path in paths:
            cut_incomplete_line(path)
        todo = [n for n, pair in enumerate(pairs) if self.open(pair)]
        progress = Progress(self.description["dataset"], len(todo))
        # Both files are written line by line, the reasoning first: a killed job loses no reasoning of a saved answer.
        with paths[0].open("a", buffering=1) as answers, paths[1].open("a", buffering=1) as reasonings:
            ask(todo)
            while llm.llm_engine.has_unfinished_requests():
                for output in llm.llm_engine.step():
                    if not output.finished:
                        continue
                    position = waiting.pop(output.request_id)
                    user, item = pair = pairs[position]
                    request = dict(user_id=user, item_id=item, attempt=self.attempts.tries[pair] + 1)
                    result, reasoning = read_reply(output, settings.answer_after, parse_score, tokenizer)
                    row = {**request, **result}
                    reasonings.write(json.dumps({**request, "reasoning": reasoning}) + "\n")
                    answers.write(json.dumps(row) + "\n")
                    self._count(row)
                    if self.open(pair):
                        ask([position])
                    progress.add(row, settled=not self.open(pair))
                    if progress.replies >= MARKER_CHECK and not self.answered:
                        raise RuntimeError(f"none of the first {MARKER_CHECK} replies contains "
                                           f"{settings.answer_after!r}: set answer_after for this model")
        progress.report()
        if waiting:
            raise RuntimeError(f"vLLM stopped without answering {len(waiting)} requests; repeat the command")


class Progress:
    def __init__(self, label: str, total: int):
        self.label, self.total = label, total
        self.pairs = self.replies = self.unscored = self.tokens = 0
        self.start = self.last = time.monotonic()

    def add(self, row: dict, settled: bool) -> None:
        """Count one reply; `settled` if its pair needs no further request."""
        self.replies += 1
        self.pairs += settled
        self.unscored += row["score"] is None
        self.tokens += row["output_tokens"]
        if time.monotonic() - self.last >= PROGRESS_S:
            self.report()

    def report(self) -> None:
        self.last = time.monotonic()
        seconds = self.last - self.start
        left = (self.total - self.pairs) * seconds / self.pairs / 3600 if self.pairs else float("nan")
        print(f"[{self.label}] {self.pairs}/{self.total} pairs, {self.pairs / seconds:.2f}/s, "
              f"{self.tokens / seconds:.0f} output tokens/s, {self.unscored} of {self.replies} replies without score, "
              f"{left:.1f} h left", flush=True)


def describe(settings: Settings) -> dict:
    """The settings that define a run. Engine options may differ between sessions, so they are kept with those."""
    values = asdict(settings)
    del values["engine"]
    return {**values, "scoring": SCORING}
