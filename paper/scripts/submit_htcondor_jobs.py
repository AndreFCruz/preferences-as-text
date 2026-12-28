#!/usr/bin/env python3
"""Expand a job file into jobs and submit them to HTCondor, or print their commands.

    # Print the command of every job without submitting (works without HTCondor):
    python paper/scripts/submit_htcondor_jobs.py --dry-run \\
        --job-file paper/scripts/jobs/amazon_Movies_TV_gpt-5/0-print-eval-data-split-stats.json \\
        --root-results-dir results/amazon_Movies_TV_gpt-5/step0

    # Submit to HTCondor, with a pause of 2.4 s between submissions (at most 25 job starts per minute):
    python paper/scripts/submit_htcondor_jobs.py --job-file <json> --root-results-dir <dir> \\
        --submit-interval-seconds 2.4

A dry run prints one shell command per job, to run by hand or with any other scheduler.

Job file format
---------------
A JSON file holds one dict, or a list of dicts whose jobs are added up. Each key becomes a ``--key-name value``
argument of the script (``true``: the flag alone; ``false`` and ``null``: left out), except:

    script_path     the Python script to run (required)
    job_*           resources of the job (``job_cpus``, ``job_memory_gb``, ``job_disk_gb``, ``job_bid``, ``job_gpus``,
                    ``job_gpu_memory_gb``, ``job_gpu_cuda_capability``), not passed to the script
    __NAME__        a comment
    param           a dict; each entry becomes ``--param KEY=VALUE``

Grids: a list is a grid axis, at the top level and inside ``param``, and a file expands to every combination of its
axes. A list of ``param`` dicts is the union of their grids. A value that is itself a list is written as a string.
This file expands to 2 x (3 x 2) = 12 jobs::

    {
        "script_path": "${PAPER_REPO_ROOT}/paper/scripts/run_eval.py",
        "job_cpus": 8,
        "dataset_dir": "${PAPER_DATA_DIR}/datasets/amazon_movies_tv",
        "dataset": "amazon_movies_tv",
        "split": "test",
        "model": "collaborative_filtering_baseline",
        "n_train_interactions": [100000, 1000000],
        "param": {"factors": [10, 50, 100], "alpha": [1.0, 40.0], "iterations": 100}
    }

Site variables, ``${PAPER_...}``, are described in ``paper_tooling/pipeline/site_config.py``; a job file that uses
one that is not set is refused. Each job runs with ``--results-dir <root>/<time>_<hash of its arguments>``.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from pprint import pprint

from dotenv import load_dotenv
from sklearn.model_selection import ParameterGrid
from textprefbench import fileio

from paper_tooling.pipeline import site_config
from paper_tooling.pipeline.htcondor_job import HtcondorJob

# Load site variables (PAPER_*) from a .env file at the repository root, if there is one. Jobs get only the
# variables of PAPER_CONDOR_ENVIRONMENT, never the submitter's environment.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def expand_grid(settings: dict) -> list[dict]:
    """Every combination of the list values of `settings`; a dict value (``param``) is expanded as a grid too."""
    axes = {}
    for key, value in settings.items():
        choices = value if isinstance(value, list) else [value]
        axes[key] = [x for choice in choices for x in (expand_grid(choice) if isinstance(choice, dict) else [choice])]
    return list(ParameterGrid(axes))


def load_jobs(job_file: Path) -> list[HtcondorJob]:
    """The jobs of a job file."""
    entries = site_config.load_job_file(job_file)
    jobs = []
    for settings in (job for entry in (entries if isinstance(entries, list) else [entries])
                     for job in expand_grid(entry)):
        if "script_path" not in settings:
            raise ValueError(f"{job_file}: script_path is missing")
        script_path = Path(settings.pop("script_path")).resolve()
        if not script_path.is_file():
            raise FileNotFoundError(f"Script not found at '{script_path}'.")
        resources = {k: v for k, v in settings.items() if k.startswith("job_")}
        kwargs = {k: v for k, v in settings.items()
                  if k not in resources and not (k.startswith("__") and k.endswith("__"))}
        jobs.append(HtcondorJob(script_path=script_path.as_posix(), kwargs=kwargs, **resources))
    return jobs


def setup_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Expand a job file into jobs; submit them to HTCondor or, with --dry-run, print their commands.")
    parser.add_argument("--job-file", type=Path, required=True, help="job file (JSON)")
    parser.add_argument("--root-results-dir", type=Path, required=True,
                        help="folder under which each job gets its results folder")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the shell command of every job without submitting anything (no HTCondor needed)")
    parser.add_argument("--submit-interval-seconds", type=float, default=0.0,
                        help="pause between submissions, to stagger the job starts (default: 0; no pause in a dry run)")
    return parser


def main():
    args = setup_arg_parser().parse_args()
    jobs = load_jobs(args.job_file)
    fileio.make_private_dirs(args.root_results_dir)  # readable by the owner alone: predictions name users
    print(f"{'Expanding' if args.dry_run else 'Launching'} {len(jobs)} job(s)...\n")

    for idx, job in enumerate(jobs):
        results_dir = args.root_results_dir / f"{datetime.now():%Y-%m-%d-%H-%M-%S}_{job.hash()}"
        job.kwargs["results_dir"] = results_dir.as_posix()
        if args.dry_run:
            print("Dry run (nothing submitted); shell command of this job:")
            print(job.get_shell_command(python=sys.executable), end="\n\n")
        else:
            if idx > 0 and args.submit_interval_seconds > 0:
                time.sleep(args.submit_interval_seconds)
            fileio.make_private_dirs(results_dir)
            print(f"Launched job with cluster-id={job.launch(results_dir)}")
        pprint(job, indent=4)
        print()

    print(f"{'Printed' if args.dry_run else 'Launched'} {len(jobs)} job(s).")


if __name__ == "__main__":
    main()
