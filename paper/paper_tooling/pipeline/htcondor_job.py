"""Job object behind ``paper/scripts/submit_htcondor_jobs.py``.

A job is a script plus keyword arguments. It renders its command line (used by ``--dry-run``, with any scheduler
or none) and can submit itself to HTCondor. The ``htcondor`` Python bindings are needed only for a real
submission. Site-specific scheduler settings come from :mod:`paper_tooling.pipeline.site_config`.
"""
from __future__ import annotations

import json
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

from textprefbench import fileio

from paper_tooling.pipeline import site_config
from paper_tooling.pipeline.commons import hash_dict


@dataclass
class HtcondorJob:
    """A generic job to run on the cluster; a job file's ``job_*`` keys override the default resources."""
    script_path: str
    kwargs: dict = field(default_factory=dict)

    job_cpus: int = 16
    job_memory_gb: int = 256
    job_disk_gb: int = 400  # must fit a whole database copy
    job_bid: int = 500      # rendered as ``jobprio = bid - 1000``

    job_gpus: int = 0
    job_gpu_memory_gb: int = 70
    job_gpu_cuda_capability: str = "9.0"

    def hash(self) -> str:
        """A hexadecimal hash of the script and its arguments."""
        return hash_dict({"executable_path": self.script_path, **self.kwargs})

    def get_argv(self) -> list[str]:
        """The command as an argument vector: script path, then ``--key value`` tokens (no interpreter)."""
        argv = [self.script_path]
        for key, value in self.kwargs.items():
            flag = f"--{key.replace('_', '-')}"
            if value is None or value is False:
                continue
            if value is True:
                argv.append(flag)
            elif isinstance(value, dict):
                for sub_key, item in value.items():
                    argv += [flag, f"{sub_key}={item}"]
            else:
                argv += [flag, str(value)]
        return argv

    def get_cmd_line_args(self) -> str:
        """`get_argv` in HTCondor's new-style arguments syntax: double-quoted, a token with a space or "&"
        single-quoted."""
        return '"' + " ".join(f"'{token}'" if " " in token or "&" in token else token
                              for token in self.get_argv()) + '"'

    def get_shell_command(self, python: str = "python") -> str:
        """The command as one shell line (POSIX quoting), to run the job by hand or with another scheduler."""
        return shlex.join([python, *self.get_argv()])

    def get_requirements(self) -> str:
        """The HTCondor ``requirements`` expression: GPU gates, then one exclusion per excluded node."""
        parts = []
        if self.job_gpus > 0:
            parts = [f"(TARGET.CUDAGlobalMemoryMb > {self.job_gpu_memory_gb * 1_000})",
                     f"(TARGET.CUDACapability >= {self.job_gpu_cuda_capability})"]
        nodes = [node.strip() for node in site_config.get("CONDOR_EXCLUDED_NODES", "").split(",")]
        return " && ".join(parts + [f'(TARGET.UtsnameNodename != "{node}")' for node in nodes if node])

    def launch(self, results_dir: str | Path) -> int:
        """Submit the job to HTCondor; returns its cluster id."""
        try:
            import htcondor  # here, since a dry run needs no bindings
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Submitting needs the `htcondor` Python bindings. Use --dry-run to print the commands and run "
                "them by hand or with another scheduler."
            ) from exc
        logs_root = site_config.get("LOGS_DIR")
        logs_dir = Path(logs_root).expanduser() / Path(results_dir).name if logs_root else Path(results_dir)
        fileio.make_private_dirs(logs_dir)  # job output may quote what the job read
        log_name = (logs_dir / "log.$(Cluster).$(Process)").as_posix()

        description = {
            "executable": sys.executable,  # correct env for the python executable
            "arguments": self.get_cmd_line_args(),
            "output": f"{log_name}.out",
            "error": f"{log_name}.err",
            "log": f"{log_name}.log",
            "request_cpus": f"{self.job_cpus}",
            "request_memory": f"{self.job_memory_gb}GB",
            "request_disk": f"{self.job_disk_gb}GB",
            "jobprio": f"{self.job_bid - 1000}",
            "request_gpus": f"{self.job_gpus}",
            "requirements": self.get_requirements(),
            # Only the site's variables: none of the submitter's shell (API keys), which other users could read
            "environment": site_config.get("CONDOR_ENVIRONMENT", ""),
        }
        if notify_user := site_config.get("CONDOR_NOTIFY_USER"):
            description.update({"notify_user": notify_user, "notification": "error"})
        if concurrency_limits := site_config.get("CONDOR_CONCURRENCY_LIMITS"):
            description["concurrency_limits"] = concurrency_limits

        cluster_id = htcondor.Schedd().submit(htcondor.Submit(description)).cluster()
        with open(Path(results_dir) / f"job_description.{cluster_id}.json", "w") as f:
            json.dump(description, f, indent=4, sort_keys=True)
        return cluster_id
