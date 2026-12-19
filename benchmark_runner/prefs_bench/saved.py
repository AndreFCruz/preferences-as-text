"""The saved files of a run, and the checks that resuming and evaluating share.

One output folder holds one run: the same model, settings and benchmark in all its datasets, shards and sessions.
"""
import json
import os
import uuid
from collections import Counter
from pathlib import Path

from .settings import InputError

# Engine options that fit a model to its GPUs. Sessions of one run may differ in these, but in no other option.
HARDWARE = {"max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "kv_cache_memory_bytes",
            "cpu_offload_gb", "pipeline_parallel_size"}
LOADED = {"effective sampling", "model_commit"}  # known only once the model is loaded


def read_rows(path: Path) -> list[dict]:
    """Rows of a JSON Lines file, without an incomplete last line: the file may still be written to."""
    if not path.exists():
        return []
    data = path.read_bytes()
    return [json.loads(line) for line in data[:data.rfind(b"\n") + 1].splitlines()]


def claim(path: Path, content: dict) -> None:
    """Create a JSON file unless it exists. Of several jobs at once, exactly one succeeds, and no job ever sees a
    partial file: a hard link is created in one step, also on file systems without locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
    temporary.write_text(json.dumps(content, indent=1) + "\n")
    try:
        os.link(temporary, path)
    except FileExistsError:
        pass
    finally:
        temporary.unlink()


def load_runs(out: Path, split: str) -> dict[Path, dict]:
    """{folder: its run.json} of every started shard of one split, refused unless all belong to one run."""
    runs = {}
    for folder in sorted(out.glob(f"*/{split}/part-*-of-*")):
        file, answers = folder / "run.json", folder / "answers.jsonl"
        # In this order, because another job may be starting: it saves run.json before its first answer.
        answered = answers.exists() and answers.stat().st_size > 0
        if not file.exists():
            if answered:
                raise InputError(f"{folder} holds answers but no run.json")
            continue  # its job has not loaded the model yet
        run = json.loads(file.read_text())
        if missing := [key for key in ("dataset", "split", "shard", "attempts", "sessions") if not run.get(key)]:
            raise InputError(f"{file} lacks {', '.join(missing)}")
        place = Path(run["dataset"], run["split"], f"part-{run['shard'].replace('/', '-of-')}")
        if folder != out / place:
            raise InputError(f"{file} belongs in {place}")
        runs[folder] = run
    check_one_run(out, runs.values())
    return runs


def check_one_run(out: Path, runs) -> None:
    """Refuse settings that differ between any sessions, and datasets split into different numbers of shards."""
    known, shards = {}, {}
    for run in runs:
        dataset, count = run["dataset"], run["shard"].partition("/")[2]
        if shards.setdefault(dataset, count) != count:
            raise InputError(f"{out}: {dataset} is split into {shards[dataset]} shards and into {count}")
        for session in run["sessions"]:
            this = identity(run, session)
            known = known or this
            changed = [key for key in known | this if known.get(key) != this.get(key)
                       and not (key in LOADED and None in (known.get(key), this.get(key)))]
            if changed:
                advice = ("finish it with the prefs-bench version in its run.json, or start again in another --out"
                          if "scoring" in changed else "use one --out per run")
                raise InputError(f"{out} holds a run with a different {', '.join(changed)} ({dataset}, shard "
                                 f"{run['shard']}); {advice}")
            known |= {key: this[key] for key in LOADED if known[key] is None}


def identity(run: dict, session: dict) -> dict:
    """What all datasets, shards and sessions of one run have in common. Files without a scoring rule have the first."""
    return {"scoring": 1, **{key: value for key, value in run.items() if key not in ("dataset", "shard", "sessions")},
            **{f"engine.{key}": value for key, value in session["engine"].items() if key not in HARDWARE},
            **{key: session.get(key) for key in ("model_path", "seed", "model_commit")},
            "effective sampling": session.get("sampling")}


class Attempts:
    """Counts the requests per pair, and refuses rows that one run cannot have written."""

    def __init__(self, allowed: int):
        self.allowed, self.tries, self.scored = allowed, Counter(), set()

    def add(self, row: dict) -> None:
        pair, score = (row["user_id"], row["item_id"]), row["score"]
        if pair in self.scored or row["attempt"] != self.tries[pair] + 1 or row["attempt"] > self.allowed:
            raise InputError(f"attempt {row['attempt']} for user {pair[0]}, item {pair[1]} is repeated, out of order, "
                             f"after a score, or more than the {self.allowed} allowed")
        if score is not None and not 0 <= score <= 1:
            raise InputError(f"score {score} for user {pair[0]}, item {pair[1]} is not between 0 and 1")
        self.tries[pair] += 1
        if score is not None:
            self.scored.add(pair)

    def open(self, pair: tuple) -> bool:
        """Whether a pair still needs a request: no score yet, and attempts left."""
        return pair not in self.scored and self.tries[pair] < self.allowed
