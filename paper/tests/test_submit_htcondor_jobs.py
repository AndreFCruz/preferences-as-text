"""submit_htcondor_jobs.py: grids, staggered starts, the submit description (a fake htcondor), dry runs and
site variables."""
from __future__ import annotations

import itertools
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import submit_htcondor_jobs
from paper_tooling.pipeline import site_config
from paper_tooling.pipeline.htcondor_job import HtcondorJob


def test_lists_expand_as_grid_axes(tmp_path):
    """At the top level and inside `param`; a list of dicts adds up the jobs of each. A string "[64]" is a value."""
    script = tmp_path / "noop.py"
    script.write_text("")
    path = tmp_path / "jobs.json"

    def jobs(entry):
        path.write_text(json.dumps(entry))
        return [(job.job_cpus, job.kwargs) for job in submit_htcondor_jobs.load_jobs(path)]

    base = {"__NOTE__": "a comment", "script_path": str(script), "job_cpus": 2}
    grid = jobs({**base, "cap": [None, 10], "param": {"factors": [1, 2], "alpha": [0.5, 1.0], "iterations": 3}})
    expected = [(2, {"cap": cap, "param": {"factors": factors, "alpha": alpha, "iterations": 3}})
                for cap in (None, 10) for alpha in (0.5, 1.0) for factors in (1, 2)]
    assert grid == expected
    union = [{"hidden": "[64]"}, {"hidden": ["[32]", "[64, 32]"], "alpha": 0.1}]
    points = [{"hidden": "[64]"}, {"hidden": "[32]", "alpha": 0.1}, {"hidden": "[64, 32]", "alpha": 0.1}]
    assert jobs({**base, "param": union}) == [(2, {"param": point}) for point in points]
    assert jobs([{**base, "seed": 1}, {**base, "seed": [2, 3], "job_cpus": 4}]) == [
        (2, {"seed": 1}), (4, {"seed": 2}), (4, {"seed": 3})]


ROOT = Path(__file__).resolve().parents[2]
SITE_SETTINGS = {
    "PAPER_CONDOR_ENVIRONMENT": "PATH=/opt/env/bin:/usr/bin LD_LIBRARY_PATH=/opt/cuda/lib64",
    "PAPER_CONDOR_NOTIFY_USER": "someone@example.org",
    "PAPER_CONDOR_EXCLUDED_NODES": "node07, node12",
    "PAPER_CONDOR_CONCURRENCY_LIMITS": "user.example:25",
}
EXCLUDED_NODES_REQUIREMENTS = '(TARGET.UtsnameNodename != "node07") && (TARGET.UtsnameNodename != "node12")'


@pytest.fixture
def fake_condor(monkeypatch):
    """Fake htcondor (records every submit; nothing reaches a schedd) and time.sleep (records every pause), in one
    event list."""
    events: list[tuple] = []
    cluster_ids = itertools.count(99000001)

    class _Schedd:
        def submit(self, description):
            cid = next(cluster_ids)
            events.append(("submit", cid, description))
            return SimpleNamespace(cluster=lambda: cid, num_procs=lambda: 1)

    monkeypatch.setitem(sys.modules, "htcondor", SimpleNamespace(Submit=dict, Schedd=_Schedd))
    monkeypatch.setattr(submit_htcondor_jobs.time, "sleep", lambda s: events.append(("sleep", s)))
    for key in [k for k in os.environ if k.startswith("PAPER_")]:
        monkeypatch.delenv(key)
    return events


def _job_file(tmp_path: Path, n_jobs: int = 3) -> tuple[Path, Path]:
    script = tmp_path / "noop.py"
    script.write_text("")
    job_file = tmp_path / "jobs.json"
    job_file.write_text(json.dumps({"script_path": str(script), "job_cpus": 2, "job_memory_gb": 8,
                                    "job_disk_gb": 20, "seed": list(range(1, n_jobs + 1))}))
    return job_file, script


def _run_submitter(monkeypatch, capsys, job_file: Path, root: Path, *extra: str) -> str:
    monkeypatch.setattr(sys, "argv", ["submit_htcondor_jobs.py", "--job-file", str(job_file),
                                      "--root-results-dir", str(root), *extra])
    submit_htcondor_jobs.main()
    return capsys.readouterr().out


def _expected_description(desc: dict, script: Path) -> dict:
    run_dir = Path(desc["output"]).parent
    log = f"{run_dir.as_posix()}/log.$(Cluster).$(Process)"
    seed = int(desc["arguments"].split("--seed ")[1].split()[0])
    return {
        "executable": sys.executable,
        "arguments": f'"{script.as_posix()} --seed {seed} --results-dir {run_dir.as_posix()}"',
        "output": f"{log}.out", "error": f"{log}.err", "log": f"{log}.log",
        "request_cpus": "2", "request_memory": "8GB", "request_disk": "20GB", "jobprio": "-500",
        "request_gpus": "0", "requirements": "", "environment": "",
    }


def test_default_submits_without_site_settings_and_without_sleeping(fake_condor, tmp_path, monkeypatch, capsys):
    job_file, script = _job_file(tmp_path)
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results")
    assert [e[0] for e in fake_condor] == ["submit"] * 3          # no pause between submissions
    assert "Dry run" not in out
    for _, cid, desc in fake_condor:
        # the full submit description: no site-specific key when no site variable is set
        assert desc == _expected_description(desc, script)
        run_dir = Path(desc["output"]).parent
        sidecar = json.loads((run_dir / f"job_description.{cid}.json").read_text())
        assert sidecar == desc


def test_site_settings_enter_the_submit_description(fake_condor, tmp_path, monkeypatch, capsys):
    for key, value in SITE_SETTINGS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PAPER_LOGS_DIR", str(tmp_path / "scheduler_logs"))
    job_file, script = _job_file(tmp_path, n_jobs=1)
    _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results")
    (_, _, desc), = fake_condor
    run_dir = next((tmp_path / "results").iterdir())
    log = f"{(tmp_path / 'scheduler_logs' / run_dir.name).as_posix()}/log.$(Cluster).$(Process)"
    assert desc == {
        **_expected_description(desc, script),
        "arguments": f'"{script.as_posix()} --seed 1 --results-dir {run_dir.as_posix()}"',
        "output": f"{log}.out", "error": f"{log}.err", "log": f"{log}.log",
        "environment": SITE_SETTINGS["PAPER_CONDOR_ENVIRONMENT"],
        "requirements": EXCLUDED_NODES_REQUIREMENTS,
        "notify_user": "someone@example.org", "notification": "error",
        "concurrency_limits": "user.example:25",
    }


def test_the_submitters_environment_stays_out_of_the_job(fake_condor, tmp_path, monkeypatch, capsys):
    """No variable of the submitter's shell (an API key, say) enters a job's environment, which other users of the
    pool can read in its ClassAd, nor the sidecar."""
    for key in ("WANDB_API_KEY", "WANDB_PROJECT", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "secret-value")
    job_file, _ = _job_file(tmp_path, n_jobs=1)
    _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results")
    (_, cid, desc), = fake_condor
    sidecar = (Path(desc["output"]).parent / f"job_description.{cid}.json").read_text()
    assert desc["environment"] == "" and "secret-value" not in json.dumps(desc) + sidecar


def test_interval_pauses_between_submissions_only(fake_condor, tmp_path, monkeypatch, capsys):
    job_file, _ = _job_file(tmp_path)
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results", "--submit-interval-seconds", "2.4")
    assert [e[0] if e[0] == "submit" else e for e in fake_condor] == [
        "submit", ("sleep", 2.4), "submit", ("sleep", 2.4), "submit"]
    assert out.count("cluster-id=9900000") == 3


def test_dry_run_never_sleeps_or_submits(fake_condor, tmp_path, monkeypatch, capsys):
    job_file, _ = _job_file(tmp_path, n_jobs=4)
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results", "--dry-run",
                         "--submit-interval-seconds", "60")
    assert fake_condor == []
    assert out.count("Dry run (nothing submitted)") == 4
    assert not list((tmp_path / "results").iterdir())     # dry runs create no run dirs


def test_dry_run_prints_one_shell_command_per_job(fake_condor, tmp_path, monkeypatch, capsys):
    """The printed command is a plain shell line: interpreter, script, then the job's arguments."""
    script = tmp_path / "noop.py"
    script.write_text("")
    job_file = tmp_path / "jobs.json"
    job_file.write_text(json.dumps({
        "script_path": str(script), "category": "Movies & TV", "use_tmp_dir": True, "skip_me": False,
        "n_train_interactions": None, "eval_params": {"hidden": "[64, 32]", "ratio": 0.2}, "seed": 7}))
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results", "--dry-run")
    lines = out.splitlines()
    command = lines[lines.index("Dry run (nothing submitted); shell command of this job:") + 1]
    argv = shlex.split(command)
    assert argv[:2] == [sys.executable, script.as_posix()]
    assert argv[2:-2] == ["--category", "Movies & TV", "--eval-params", "hidden=[64, 32]", "--eval-params",
                          "ratio=0.2", "--seed", "7", "--use-tmp-dir"]
    assert argv[-2] == "--results-dir" and argv[-1].startswith((tmp_path / "results").as_posix())


def test_shell_command_and_htcondor_arguments_agree():
    job = HtcondorJob(script_path="/x/run.py", kwargs={
        "category": "Movies & TV", "flag": True, "off": False, "none": None,
        "eval_params": {"a": "b c", "n": 3}, "name": "plain"})
    condor_arguments = job.get_cmd_line_args()
    assert condor_arguments.startswith('"') and condor_arguments.endswith('"')
    assert "--category 'Movies & TV'" in condor_arguments and "--eval-params 'a=b c'" in condor_arguments
    assert shlex.split(condor_arguments[1:-1]) == job.get_argv()
    assert shlex.split(job.get_shell_command(python="python3")) == ["python3", *job.get_argv()]


def test_a_none_value_omits_its_flag():
    """A JSON null (the uncapped job of a grid axis such as "n_train_interactions": [null, 1000]) renders no flag,
    never the string 'None', which the script's type=int would refuse; a value renders its flag."""
    job = HtcondorJob(script_path="/x/run.py", kwargs={"n_train_interactions": None, "seed": 123})
    assert job.get_argv() == ["/x/run.py", "--seed", "123"] and "None" not in job.get_cmd_line_args()
    capped = HtcondorJob(script_path="/x/run.py", kwargs={"n_train_interactions": 1000})
    assert capped.get_cmd_line_args() == '"/x/run.py --n-train-interactions 1000"'


def test_excluded_nodes_for_cpu_and_gpu_jobs(monkeypatch):
    monkeypatch.delenv("PAPER_CONDOR_EXCLUDED_NODES", raising=False)
    assert HtcondorJob(script_path="/x/run.py").get_requirements() == ""
    monkeypatch.setenv("PAPER_CONDOR_EXCLUDED_NODES", "node07, node12")
    assert HtcondorJob(script_path="/x/run.py").get_requirements() == EXCLUDED_NODES_REQUIREMENTS
    gpu = HtcondorJob(script_path="/x/run.py", job_gpus=1, job_gpu_memory_gb=150, job_gpu_cuda_capability="10.0")
    assert gpu.get_requirements() == (
        f"(TARGET.CUDAGlobalMemoryMb > 150000) && (TARGET.CUDACapability >= 10.0) && {EXCLUDED_NODES_REQUIREMENTS}")


def test_job_file_site_variables_are_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_DATA_DIR", "/srv/data")
    monkeypatch.setenv("PAPER_DB_DIR", "/srv/db")
    monkeypatch.delenv("PAPER_REPO_ROOT", raising=False)
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps([{
        "script_path": "${PAPER_REPO_ROOT}/paper/scripts/x.py",
        "db_path": "${PAPER_DB_DIR}/amazon/amazon.db",
        "eval_params": {"model_user_to_tags_path": ["${PAPER_DATA_DIR}/a.json",
                                                    "${PAPER_DATA_DIR}/b.json"]},
        "output_dir": "${PAPER_DATA_DIR}/out", "seed": 1, "use_tmp_dir": True,
    }]))
    (job,) = site_config.load_job_file(job_file)
    assert job == {
        "script_path": f"{ROOT.as_posix()}/paper/scripts/x.py",   # the only variable with a default
        "db_path": "/srv/db/amazon/amazon.db",
        "eval_params": {"model_user_to_tags_path": ["/srv/data/a.json", "/srv/data/b.json"]},
        "output_dir": "/srv/data/out", "seed": 1, "use_tmp_dir": True,
    }
    monkeypatch.setenv("PAPER_REPO_ROOT", "/opt/code")
    assert site_config.load_job_file(job_file)[0]["script_path"] == "/opt/code/paper/scripts/x.py"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_job_file_with_an_unset_site_variable_is_refused(tmp_path, monkeypatch, value):
    monkeypatch.setenv("PAPER_DATA_DIR", "/srv/data")
    if value is None:
        monkeypatch.delenv("PAPER_DB_DIR", raising=False)
    else:
        monkeypatch.setenv("PAPER_DB_DIR", value)
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps({"script_path": "x.py", "db_path": "${PAPER_DB_DIR}/amazon/amazon.db"}))
    with pytest.raises(site_config.UnsetSiteVariableError, match="PAPER_DB_DIR"):
        site_config.load_job_file(job_file)


def test_only_a_submission_needs_htcondor(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "htcondor", None)
    job = HtcondorJob("sample.py")
    assert "sample.py" in job.get_shell_command()
    with pytest.raises(ModuleNotFoundError, match="Submitting needs"):
        job.launch(tmp_path)
