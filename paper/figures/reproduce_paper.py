"""Rebuild the paper plots and results tables from the extracted paper-results.tar.gz, or draw them for another model
from the results of `export_study.py`, which hold no reference to compare with.

`--ties numpy-2.3.5` (the default) ranks tied scores in the order NumPy 2.3.5 sorted them for the paper
(`textprefbench.metrics.argsort_numpy_2_3_5`), so the tables match the paper cell for cell. `--ties average` takes the
expectation over tie orders (the benchmark's convention) and reports how many cells still match; runs whose
predictions the archive does not hold keep their stored means, which use the paper's order.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
TABLES = {"table_base_models_cf-variants.tex": 168, "table_all_models_cf-variants.tex": 264}
TIES = ("numpy-2.3.5", "average")
# Runs a plotting script (argv[1:]) with the ranking metrics in the tie mode "average": every per-user metric of
# paper_tooling goes through paper_user_metrics, and the means the archive stores (of the paper's order: in eval_metrics
# and the sidecar files) are read only for runs without predictions (RANKING_VERSION) and never overwritten. Workers
# (multiprocessing.Pool) are forked, so they inherit the patch; a fresh interpreter (the spawn and forkserver start
# methods) would import the unpatched modules.
AVERAGE_TIES = """
import multiprocessing, runpy, sys
from pathlib import Path
if "fork" not in multiprocessing.get_all_start_methods():
    sys.exit("--ties average needs the fork start method of multiprocessing (Linux or macOS)")
multiprocessing.set_start_method("fork", force=True)
from paper_tooling import metrics, results
paper = metrics.paper_user_metrics
metrics.paper_user_metrics = lambda labels, scores, names, *, ties=None: paper(labels, scores, names, ties="average")
results.RANKING_VERSION = "average"
results._write_sidecar = lambda path, means: None
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name="__main__")
"""
MAIN_PLOTS = {
    "cf_scaling_hero_*.pdf": "fig1.pdf",
    "cf_winrate_grid_x-*.pdf": "fig4.pdf",
    "*-all-ensembles-ndcg-at-10-stacked.test.pdf": "fig5.pdf",
    "*-all-ensembles-ndcg-at-10.test.pdf": "fig5-wide.pdf",
}


def cells(path):
    """Read values and significance marks independently of the table layout."""
    result = []
    for line in path.read_text().splitlines():
        if line.startswith("%"):
            continue
        for part in line.rsplit(r"\\", 1)[0].split("&"):
            cell = re.fullmatch(r"(?:\\(?:textbf|underline)\{)?\d\.\d{3}\}?", part.strip())
            if cell:
                result.append(cell.group())
    return result


def compare_tables(archive, output, ties=TIES[0]):
    """Count the table cells (values and significance marks) that differ from the paper's; with the paper's tie
    order every cell must match."""
    mismatches = 0
    for name, count in TABLES.items():
        generated = output / "tables" / name
        reference = archive / "reference/paper_tables" / name
        scores, expected = cells(generated), cells(reference)
        if len(scores) != count or len(expected) != count:
            raise ValueError(f"{name} should have {count} cells")
        differences = sum(x != y for x, y in zip(scores, expected))
        if not differences and generated.read_text() != reference.read_text():
            raise ValueError(f"{name} has matching scores but different LaTeX. Check labels and layout.")
        mismatches += differences
        print(f"{name} has {differences} differences in {count} cells including significance marks")
    total = sum(TABLES.values())
    print(f"{total - mismatches} of {total} table cells match the paper (ties: {ties})")
    if mismatches and ties == TIES[0]:
        raise SystemExit(
            f"{mismatches} table cells differ. "
            "Check the environment and archive version against docs/paper/results.md."
        )


def collect_plots(archive, output, main_only):
    reference = archive / "reference/paper_figures"
    combined = output / "plots/amazon_and_goodreads_all/test"
    figs = output / "figures"
    if main_only:
        mapping = {}
        for pattern, short_name in MAIN_PLOTS.items():
            matches = list(reference.glob(pattern))
            if len(matches) != 1:
                raise ValueError(f"Expected one reference for {short_name} in {reference}.")
            mapping[matches[0].name] = short_name
    else:
        mapping = {pdf.name: pdf.name for pdf in reference.glob("*.pdf") if not pdf.name.endswith(".drawio.pdf")}
        if len(mapping) != 12:
            raise ValueError(f"Expected 12 reference plots in {reference}.")
    for pdf in combined.rglob("*.pdf"):
        if pdf.name in mapping:
            shutil.copyfile(pdf, figs / mapping[pdf.name])

    def contents(pdf):
        return re.sub(rb"/CreationDate \([^)]*\)", b"", pdf.read_bytes())

    for original, name in sorted(mapping.items()):
        generated = figs / name
        if not generated.is_file():
            raise FileNotFoundError(f"Missing generated plot {generated}")
        status = "match" if contents(generated) == contents(reference / original) else "different"
        print(f"PDF {status} after masking creation time  {name}")
    print(f"Saved {len(mapping)} plots in {figs}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Directory holding the extracted results")
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tables", action="store_true", help="Only Table 1 and the full appendix results table")
    mode.add_argument("--main", action="store_true", help="Only Figs. 1, 4 and 5, including both layouts of Fig. 5")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 5), help="Concurrent plotting commands")
    parser.add_argument("--ties", choices=TIES, default=TIES[0],
                        help="Order of tied scores in the ranking metrics (default: the paper's, numpy-2.3.5)")
    args = parser.parse_args()
    args.archive, args.output = args.archive.resolve(), args.output.resolve()
    required = ["results"]
    if (args.archive / "reference").is_dir():
        required += [] if args.tables else ["reference/paper_figures"]
        required += [] if args.main else ["reference/paper_tables"]
    if not args.main and not args.tables:
        required.append("figure_inputs")
    for name in required:
        if not (args.archive / name).is_dir():
            parser.error(f"Missing {args.archive / name}. Check the archive location and extraction.")
    if any((args.output / name).exists() for name in ("figures", "plots", "tables")):
        parser.error("Choose a fresh output directory to avoid mixing runs.")
    return args


def finish(archive, output, args):
    """Collect the plots in <output>/figures and compare them and the tables with the archive's reference, if any."""
    if not (archive / "reference").is_dir():
        for pdf in (output / "plots/amazon_and_goodreads_all").rglob("*.pdf"):
            shutil.copyfile(pdf, output / "figures" / pdf.name)
        return
    if not args.tables:
        collect_plots(archive, output, args.main)
    if not args.main:
        compare_tables(archive, output, args.ties)
        if args.ties == TIES[0]:
            print(f"Both LaTeX tables match the paper in {output / 'tables'}")


def main():
    args = parse_args()
    archive, output = args.archive, args.output
    results, figs = archive / "results", output / "figures"
    if not args.tables:
        figs.mkdir(parents=True)
    env = dict(os.environ, MPLBACKEND="Agg")

    def run(script, *options):
        prefix = ["-c", AVERAGE_TIES] if args.ties == "average" else []
        subprocess.run([sys.executable, "-u", *prefix, HERE / script, *options], check=True, env=env)

    common = ["--selection-metric", "user_wise_ndcg_at_10", "--results-root", results, "--imgs-root", output / "plots"]
    commands = [] if args.tables else [
        ("main_paper_plots.py", *(["--main-only"] if args.main else []), "--metric", "ndcg_at_10",
         "--variants", "all-selected-models-cf-train-interactions-1M", *common),
        ("plot_cf_scaling_curve.py", "--paper-hero", "--win-rate-grid", "--x-axis-mode", "interactions",
         "--splits", "test", "--metric", "user_wise_ndcg_at_10", *common),
    ]
    if not args.main:
        commands.insert(0, ("build_ensemble_tables.py", "--results-root", results, "--output-dir", output / "tables"))
    if not args.main and not args.tables:
        commands.append(("plot_supplement.py", "--archive", archive, "--output", figs))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, *command) for command in commands]
        for future in futures:
            future.result()
    finish(archive, output, args)


if __name__ == "__main__":
    main()
