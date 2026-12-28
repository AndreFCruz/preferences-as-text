"""Command `baselines`: score the reference methods of the leaderboard, or check them against the published rows."""
from __future__ import annotations

import argparse
import sys
import typing
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import baselines as methods
from textprefbench import datasets, fileio
from textprefbench.cli import _common, data
from textprefbench.datasets import SPLITS
from textprefbench.errors import Incomplete, InputError, MissingExtra

if TYPE_CHECKING:
    from textprefbench.data import Benchmark

PAIR = ["user_id", "item_id"]
METRICS = ("ndcg@10", "auc", "mrr")  # the summaries of the reference rows, in leaderboard order


def configure(command: str, parser: argparse.ArgumentParser) -> None:
    """Add the arguments of `baselines` and set its handler."""
    parser.add_argument("methods", nargs="*", metavar="METHOD",
                        help="methods to score (see --list; default: those read from files, clicks_1m with "
                             "--linked, and the runs of --runs; with --check, every method)")
    _common.add_data(parser)
    group = parser.add_argument_group("select")
    group.add_argument("--dataset", action="append", metavar="NAME",
                       help="dataset to use; repeat for several (default: all present)")
    group.add_argument("--split", choices=SPLITS,
                       help="split of users (default: test; --check takes the splits of the reference rows)")
    group.add_argument("--matched", action="store_true",
                       help="the first 100 sampled test users (the leaderboard's GPT-6 rows), as matched_results.json")
    group = parser.add_argument_group("baselines")
    group.add_argument("--list", action="store_true", help="list the methods and what they need")
    group.add_argument("--check", action="store_true",
                       help="compare with reference_results.json (matched_results.json with --matched); exit 1 if a "
                            "method differs")
    group.add_argument("--refit", action="store_true",
                       help="fit categorical_mlp instead of reading its published predictions")
    group.add_argument("--linked", type=Path, metavar="DIR",
                       help="an output of `textprefbench link rebuild`, or the --data dataset directory, for clicks_1m")
    group.add_argument("--runs", action="append", default=[], type=_common.run_folder, metavar="KEY=DIR",
                       help="score a saved run as method KEY (text_<name>), e.g. --runs text_mymodel=runs/mymodel; "
                            "repeat for several")
    group.add_argument("--threads", type=_common.positive, metavar="N",
                       help="threads of the ALS fits (default: all cores for clicks_1m, 3 for item ALS)")
    group.add_argument("--seed", type=int, default=0, metavar="N", help="seed of the fits (default: 0)")
    group.add_argument("--save", type=Path, metavar="FILE",
                       help="add the summaries to this JSON file (the shape of reference_results.json)")
    group.add_argument("--export", type=Path, metavar="DIR",
                       help="also write the scores, <DIR>/<method>/<split>/<dataset>.parquet")
    parser.set_defaults(handler=baselines)


def baselines(args: argparse.Namespace) -> int | None:
    keys = list(dict.fromkeys(args.methods))
    options = methods.Options(threads=args.threads, seed=args.seed, refit=args.refit, runs=_common.runs(args.runs))
    for key in keys:  # unknown names fail before any work
        methods.method(key, options)
    if args.list:
        print(_methods_table(keys or [*methods.METHODS, *options.runs], options))
        return None
    if args.check:
        for flag, value in (("--split", args.split), ("--save", args.save), ("--export", args.export)):
            if value is not None:
                raise InputError(f"--check compares every split of the reference rows and writes nothing: leave out "
                                 f"{flag}, or score without --check")
        return _check(args, keys, options)
    return _score(args, keys, options)


def _methods_table(keys: list[str], options: methods.Options) -> str:
    lines = ["| Method | Name | Kind | Needs | Reference row |", "|---|---|---|---|---|"]
    for key in keys:
        found = methods.method(key, options)
        row = "if published" if found.kind == "run" else "yes" if found.reference else "no"  # --list reads no data
        lines.append(f"| {key} | {found.label} | {found.kind} | {found.needs} | {row} |")
    return "\n".join(lines)


def _check(args: argparse.Namespace, keys: list[str], options: methods.Options) -> int:
    bench = data.open_benchmark(args, linked=args.linked)
    names = data.datasets(bench, args.dataset) if args.dataset else None
    checks = methods.check(bench, keys or None, names, matched=args.matched, options=options)
    skipped: dict[tuple[str, str], list[methods.Check]] = {}
    for found in checks:
        if found.status == "skipped":  # a reason names its dataset: grouped with the name left out
            skipped.setdefault((found.method, found.detail.replace(found.dataset, "<dataset>")), []).append(found)
        else:
            print(f"{found.status:8} {found.dataset} {found.method} {found.split}: {found.detail}")
    for (key, detail), group in skipped.items():  # after the others, one line per method and reason
        where = list(dict.fromkeys(found.dataset for found in group))
        splits = ", ".join(dict.fromkeys(found.split for found in group))
        where, detail = (where[0], group[0].detail) if len(where) == 1 else (f"{len(where)} datasets", detail)
        print(f"{'skipped':8} {where} {key} {splits}: {detail}")
    counts = Counter(found.status for found in checks)
    print(", ".join(f"{counts[status]} {status}" for status in typing.get_args(methods.Status) if counts[status])
          or "nothing to check")
    return 1 if counts["differs"] else 0


def _score(args: argparse.Namespace, keys: list[str], options: methods.Options) -> None:
    """Score each method on each dataset and print the tables; write --export and --save."""
    split = args.split or "test"
    if args.matched and split != "test":
        raise InputError("the matched users are test users: leave out --split train")
    bench = data.open_benchmark(args, linked=args.linked)
    for flag, value in (("--save", args.save), ("--export", args.export)):
        if value is not None:
            data.outside(bench, value, flag)
    names = data.datasets(bench, args.dataset)
    chosen = keys or [*(key for key, found in methods.METHODS.items() if found.kind == "file"),
                      *(["clicks_1m"] if args.linked is not None else []), *options.runs]
    if args.export is not None:  # the scores name users, which in a dataset directory are source ids
        fileio.check_private(args.export, "--export", "write it elsewhere")
    if args.save is not None:  # a file save would refuse fails before the fits
        methods.check_save(args.save, chosen, "matched" if args.matched else "full",
                           refit=split if args.refit and "categorical_mlp" in chosen else None, datasets=names)
    scored = _scored(args, bench, names, chosen, split, options, skip=not keys)
    if not scored:
        print("Nothing scored", file=sys.stderr)
        return
    print(_table(scored, names, options))
    if args.save is not None:
        methods.save(args.save, scored)
    for row in scored if args.export is not None else ():
        folder = args.export / row.method / (split if row.rows == "full" else f"{split}-{row.rows}")  # matched apart
        frame = row.candidates[PAIR].assign(score=row.scores)
        fileio.write_table_private(datasets.to_arrow(frame, where=str(folder)), folder / f"{row.dataset}.parquet")


def _scored(args: argparse.Namespace, bench: Benchmark, names: list[str], keys: list[str], split: str,
            options: methods.Options, *, skip: bool) -> list[methods.Scored]:
    """The methods `keys` on each dataset. With `skip` (the default methods: those read from files, clicks_1m with
    --linked, and the runs), a method is skipped, with the reason, where an optional input is missing; otherwise
    that stops."""
    scored = []
    for dataset in names:
        for key in keys:
            try:
                scored.append(methods.score(bench, key, dataset, split, matched=args.matched, options=options))
            except (InputError, Incomplete, MissingExtra) as reason:
                if not skip:
                    raise
                print(f"{dataset} {key}: skipped: {reason}", file=sys.stderr)
    return scored


def _table(scored: list[methods.Scored], names: list[str], options: methods.Options) -> str:
    """One Markdown table per metric: methods by datasets, means of the summaries. A mean over fewer users than the
    most of its column (such as the first 100 sampled test users of the leaderboard's GPT-6 rows) names its number of
    users, and a note says so."""
    blocks, fewer = _common.metric_tables(scored, names, METRICS, _common.LABELS.__getitem__,
                                          lambda key: methods.method(key, options).label,
                                          lambda row, metric: f"{row.result[metric]['mean']:.4f}")
    if fewer:
        blocks.append("(N users): a mean over fewer users than the other rows of its column, so not comparable with "
                      "them; --matched scores every method on the first 100 sampled test users (the leaderboard's "
                      "GPT-6 rows).")
    return "\n\n".join(blocks)
