#!/usr/bin/env python3
"""Print the summary of the paper's user split of a source database (`paper_tooling.split_stats`), and optionally
write the appendix statistics.

    python paper/scripts/print_split_stats.py --db-path "$PAPER_DB_DIR/goodreads/goodreads.db" \\
        --category fantasy_paranormal --dataset goodreads_fantasy_paranormal \\
        --appendix-stats --results-dir results/goodreads_fantasy_paranormal/step0

The split options are those of paper/scripts/build_dataset.py (defaults: the paper's job files). `--appendix-stats`
writes <results-dir>/appendix_stats.json: per split, and per profile and eval view of the train and test users,
the counts and the binned distributions of interactions per user and item and of review lengths;
`--appendix-include-dataset` adds those of the whole database (slow).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from build_dataset import add_source_arguments, load_source, split_config
from textprefbench import fileio
from textprefbench.errors import InputError, TextPrefBenchError, writing

from paper_tooling import protocol, split_stats
from paper_tooling.pipeline.commons import basic_logging, failed, sanitize_name, script_parser


def build_parser() -> argparse.ArgumentParser:
    parser = script_parser(__doc__, None)
    add_source_arguments(parser)
    parser.add_argument("--appendix-stats", action="store_true", help="write <results-dir>/appendix_stats.json")
    parser.add_argument("--appendix-include-dataset", action="store_true",
                        help="with --appendix-stats: also the distributions over the whole database")
    parser.add_argument("--results-dir", type=Path, default=None, help="folder of appendix_stats.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    basic_logging(args)
    try:
        if args.appendix_stats and args.results_dir is None:
            raise InputError("--appendix-stats needs --results-dir, the folder of appendix_stats.json")
        config = split_config(args)
        if args.appendix_stats:  # before the database loads
            path = fileio.check_private(args.results_dir / "appendix_stats.json", "--results-dir", "choose another one",
                                        file=True, git_ignored=False)
        source = load_source(args)
        split = protocol.split_users(source, config, np.random.RandomState(config.seed))
        summary = split_stats.split_summary(source, split)
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        if args.appendix_stats:
            appendix = split_stats.appendix_statistics(source, split, include_dataset=args.appendix_include_dataset)
            text = json.dumps({"dataset_tag": f"{source.source}_{sanitize_name(source.category)}",
                               "split_details": dataclasses.asdict(split.config), "basic_summary": summary,
                               "appendix_statistics": appendix}, indent=2, sort_keys=True, default=str)
            with writing(f"cannot write {path}", "choose another --results-dir"):
                fileio.write_atomic(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
            print(f"Wrote {path}", file=sys.stderr)  # stdout holds only the summary: step-0 logs are read as JSON
    except (TextPrefBenchError, OSError) as error:
        return failed(error)
    return 0


if __name__ == "__main__":
    sys.exit(main())
