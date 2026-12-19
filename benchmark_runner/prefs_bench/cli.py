"""Command line: preview a prompt, run a model, evaluate its answers."""
import argparse
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__, generate, results, settings
from .benchmark import Benchmark


def shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdecimal() and count.isdecimal() and int(index) < int(count)):
        raise argparse.ArgumentTypeError("use i/n with 0 <= i < n, e.g. 0/4")
    return int(index), int(count)


def positive(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prefs-bench",
                                     description="Score LLMs on TextPrefBench with vLLM.")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True, help="downloaded copy of the benchmark")
    common.add_argument("--dataset", action="append", help="dataset to use; repeat for several (default: all six)")
    common.add_argument("--split", choices=["test", "train"], default="test")
    common.add_argument("--max-users", type=positive, help="users per dataset, in the benchmark's sampling order "
                        "(default: all; 100 are the users of the GPT-6 Luna rows)")

    linked = argparse.ArgumentParser(add_help=False)
    linked.add_argument("--linked", type=Path, help="local rebuild (see the benchmark's LINKING.md): use the items' "
                        "original text and reviews instead of the public descriptions")

    commands.add_parser("preview", parents=[common, linked], help="print the first prompt of each dataset; no GPU")

    run = commands.add_parser("run", parents=[common, linked], help="generate and score answers; resumes if repeated")
    run.add_argument("--model", required=True, help="local model folder or Hugging Face id")
    run.add_argument("--out", type=Path, required=True, help="folder of this run; use one per model and input")
    run.add_argument("--gpus", type=positive, help="GPUs to split the model over (default: all visible)")
    run.add_argument("--shard", type=shard, default=(0, 1), metavar="i/n",
                     help="run only every n-th user, from the i-th")
    run.add_argument("--attempts", type=positive, default=5, help="most requests per pair without a score (default: 5)")
    run.add_argument("--seed", type=int, default=0, help="seed of the vLLM engine")
    run.add_argument("--trust-remote-code", action="store_true", help="let the model's repository run its own Python "
                     "code on this machine, for models that need it")
    run.add_argument("--settings", help="settings file (default: the one in prefs_bench/models/ that fits the name)")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                     help="override one setting, e.g. --set sampling.max_tokens=8192")

    evaluate = commands.add_parser("evaluate", parents=[common], help="compute the metrics of a run")
    evaluate.add_argument("--out", type=Path, required=True, help="folder given to `run`")
    evaluate.add_argument("--save", type=Path, help="also write the metrics to this JSON file")
    evaluate.add_argument("--predictions", type=Path, help="also write one score file per dataset to this folder")
    return parser


def preview(args, bench: Benchmark) -> None:
    for dataset in args.dataset:
        pairs, chats = bench.requests(dataset, args.split, args.max_users or 1)
        print(f"===== {dataset}: first of {len(pairs)} prompts\n")
        for message in chats[0]:
            print(f"--- {message['role']}\n{message['content']}\n")


def run(args, bench: Benchmark) -> None:
    options = settings.load(args.model, args.settings, args.overrides)
    print(f"Settings from {args.settings or settings.find_file(args.model) or 'default.toml only'}: {options}")
    if args.trust_remote_code:
        options.engine["trust_remote_code"] = True
    elif options.engine.get("trust_remote_code"):
        raise settings.InputError("these settings run Python code from the model's repository; if you have checked "
                                  "that code, allow it with --trust-remote-code")
    index, count = args.shard
    planned = {"model_path": args.model, "seed": args.seed, "engine": options.engine}
    work = []
    for dataset in args.dataset:
        pairs, chats = bench.requests(dataset, args.split, args.max_users, args.shard)
        pairs = list(pairs.itertuples(index=False, name=None))
        description = {"model": settings.model_name(args.model), "dataset": dataset, "split": args.split,
                       "max_users": args.max_users, "shard": f"{index}/{count}", "attempts": args.attempts,
                       "items": "linked text and reviews" if args.linked else "public descriptions",
                       "benchmark_manifest_sha256": bench.manifest_sha256(), **generate.describe(options)}
        state = generate.Run(args.out, description, planned, pairs)
        if any(state.open(pair) for pair in pairs):
            work.append((state, pairs, chats))
        else:
            print(f"{dataset}: already complete ({len(pairs)} pairs)")
    if not work:
        return

    started = time.time()
    llm, sampling, loaded = generate.start_engine(args.model, options, args.gpus, args.seed)
    session = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), **planned, **loaded,
               "load_s": round(time.time() - started),
               "versions": {"prefs-bench": __version__, **{name: installed(name) for name in
                            ("vllm", "torch", "transformers")}}}
    print(f"Model loaded in {session['load_s']} s on {session['gpus']}\n{session['sampling']}", flush=True)
    for state, pairs, chats in work:
        state.add_session(session)
        state.score(llm, sampling, options, pairs, chats, bench.parse_score)


def installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def evaluate(args, bench: Benchmark) -> None:
    found = results.evaluate(bench, args.out, args.split, args.dataset, args.max_users, args.predictions)
    if not found:
        raise SystemExit(f"No complete dataset under {args.out}")
    print(results.show(found, len(args.dataset)))
    if args.save:
        results.save(found, args.save)


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        bench = Benchmark(args.data, getattr(args, "linked", None))
        args.dataset = list(dict.fromkeys(args.dataset or bench.datasets))
        if unknown := set(args.dataset) - set(bench.datasets):
            parser.error(f"unknown dataset {', '.join(sorted(unknown))}; choose from {', '.join(bench.datasets)}")
        {"preview": preview, "run": run, "evaluate": evaluate}[args.command](args, bench)
    except settings.InputError as error:
        parser.error(str(error))
