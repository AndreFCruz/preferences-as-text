"""Collect the saved answers of a run and compute the benchmark's metrics."""
import json
from pathlib import Path

import pandas as pd

from .benchmark import PAIR, Benchmark
from .saved import Attempts, load_runs, read_rows
from .settings import InputError

UNSCORED = 0.5  # the benchmark's neutral score for a pair that never got one


class Incomplete(ValueError):
    """Pairs or shards are still missing; the rest may be fine."""


def load_parts(folder: Path) -> dict[Path, dict]:
    """{shard folder: its run.json} of the folder <out>/<dataset>/<split>, once every shard has started."""
    runs = {part: run for part, run in load_runs(folder.parents[1], folder.name).items() if part.parent == folder}
    if not runs:
        raise Incomplete("not started")
    shards = {run["shard"] for run in runs.values()}
    count = int(next(iter(shards)).partition("/")[2])
    if missing := [shard for shard in (f"{n}/{count}" for n in range(count)) if shard not in shards]:
        raise Incomplete(f"incomplete: shard {', '.join(missing)} not started")
    return runs


def load_answers(folder: Path) -> tuple[pd.DataFrame, int]:
    """(every saved request of the folder <out>/<dataset>/<split> with its shard, attempts allowed per pair)."""
    runs = load_parts(folder)
    allowed = next(iter(runs.values()))["attempts"]
    attempts, rows = Attempts(allowed), []
    for part, run in runs.items():
        for row in read_rows(part / "answers.jsonl"):
            attempts.add(row)
            rows.append({**row, "shard": int(run["shard"].partition("/")[0])})
    return pd.DataFrame(rows, columns=[*PAIR, "shard", "score", "finish_reason", "output_tokens"]), allowed


def check_pairs(bench: Benchmark, folder: Path, answers: pd.DataFrame) -> None:
    """Refuse answers for pairs that their shard was not asked for."""
    runs = load_parts(folder)
    asked = bench.pairs(folder.parent.name, folder.name, next(iter(runs.values())).get("max_users"), len(runs))
    if foreign := len(answers) - len(answers.merge(asked, on=[*PAIR, "shard"])):
        raise InputError(f"{folder}: {foreign} answers are for pairs outside their shard, the run's --max-users or "
                         "the benchmark")


def final_scores(candidates: pd.DataFrame, answers: pd.DataFrame, attempts: int) -> pd.Series:
    """One score per candidate row, in order; NaN where all `attempts` requests failed to give one."""
    scored = answers.dropna(subset=["score"])
    tries = answers.groupby(PAIR).size().rename("tries").reset_index()
    pairs = candidates[PAIR].merge(scored[[*PAIR, "score"]], on=PAIR, how="left").merge(tries, on=PAIR, how="left")
    unfinished = int((pairs.score.isna() & ~(pairs.tries >= attempts)).sum())
    if unfinished:
        raise Incomplete(f"incomplete: {unfinished} of {len(candidates)} pairs still need an answer")
    return pairs.score.astype(float)


def evaluate(bench: Benchmark, out: Path, split: str, datasets: list[str], max_users: int | None = None,
             predictions: Path | None = None) -> dict:
    """{dataset: metrics and counts} of the complete datasets under `out`; optionally saves the scores used.
    Prints why a dataset is left out, and raises InputError for answers that one run cannot have written."""
    manifest = bench.manifest_sha256()
    if any(run.get("benchmark_manifest_sha256") != manifest for run in load_runs(out, split).values()):
        raise InputError(f"{out} was run with another version of the benchmark than --data; use the same copy")
    results = {}
    for dataset in datasets:
        try:
            answers, attempts = load_answers(out / dataset / split)
            check_pairs(bench, out / dataset / split, answers)
            candidates = bench.candidates(dataset, split, max_users)
            scores = final_scores(candidates, answers, attempts)
        except Incomplete as reason:
            print(f"{dataset}: {reason}")
            continue
        used = answers.merge(candidates[PAIR], on=PAIR)
        results[dataset] = {
            **bench.metrics(candidates, scores.fillna(UNSCORED)), "n_pairs": len(candidates),
            "unscored_pairs": int(scores.isna().sum()), "requests": len(used),
            "truncated_requests": int((used.finish_reason == "length").sum()),
            "mean_output_tokens": round(float(used.output_tokens.mean()), 1)}
        if predictions:
            predictions.mkdir(parents=True, exist_ok=True)
            candidates[PAIR].assign(score=scores.fillna(UNSCORED)).to_parquet(
                predictions / f"{dataset}.parquet", index=False)
    return results


def show(results: dict, total: int) -> str:
    """A Markdown table, with the mean over datasets when there are several; `total` datasets were asked for."""
    metrics = ["ndcg@10", "auc", "mrr"]
    lines = ["| Dataset | Users | NDCG@10 | AUC | MRR | Unscored | Output tokens |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, row in results.items():
        values = " | ".join(f"{row[name]['mean']:.4f}" for name in metrics)
        lines.append(f"| {dataset} | {row['n_users']} | {values} | {row['unscored_pairs']} | "
                     f"{row['mean_output_tokens']:.0f} |")
    if len(results) > 1:
        means = " | ".join(f"{sum(row[name]['mean'] for row in results.values()) / len(results):.4f}"
                           for name in metrics)
        label = f"Mean of {total}" if len(results) == total else f"Partial mean, {len(results)} of {total}"
        lines.append(f"| {label} | | {means} | | |")
    return "\n".join(lines)


def save(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1) + "\n")
