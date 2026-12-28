"""Download, location and file checks, with huggingface_hub replaced by a fake that copies a synthetic download."""
import errno
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError, RevisionNotFoundError

from textprefbench import fileio, hub
from textprefbench.errors import InputError, IntegrityError, RunStopped

OTHER = "2" * 40  # an untested commit


def _hub_error(cls, status: int | None = None):
    """An exception of huggingface_hub's `cls` without an HTTP exchange; `status`: its response's status code."""
    error = cls.__new__(cls)
    Exception.__init__(error, f"{cls.__name__} for the test")
    if status is not None:
        error.response = SimpleNamespace(status_code=status)
    return error


def run_script(script: str, *args, cwd: Path, drop=(), **env: str) -> subprocess.CompletedProcess:
    """`script` in a fresh Python with the package and the tests' `fakes`, os.environ without `drop`, and `env`."""
    environment = {name: value for name, value in os.environ.items() if name not in drop}
    environment |= {"PYTHONPATH": os.pathsep.join([str(Path(hub.__file__).parents[1]), str(Path(__file__).parent)])}
    environment |= env
    return subprocess.run([sys.executable, "-c", script, *map(str, args)], capture_output=True, text=True,
                          env=environment, timeout=300, cwd=cwd)


class FakeHub:
    """The Hub for two commits (the tested one and OTHER) of the same synthetic download, and a local cache."""

    def __init__(self, remote: Path, cache: Path) -> None:
        self.remote, self.cache = remote, cache
        self.calls: list[tuple] = []
        self.branches = {"main": hub.TESTED_REVISION, "dev": OTHER}
        self.fail: Exception | None = None

    @property
    def repo(self) -> Path:
        return self.cache / hub.CACHE_FOLDER

    def snapshot(self, commit: str) -> Path:
        return self.repo / "snapshots" / commit

    def _cached_ref(self, revision: str) -> str | None:
        """As the real cache: a branch is known offline only through refs/<branch>."""
        ref = self.repo / "refs" / revision
        return ref.read_text() if ref.is_file() else None

    def _commit(self, revision: str, local_files_only: bool, record: bool = False) -> str:
        if revision in self.branches.values():
            return revision
        if local_files_only:
            if (commit := self._cached_ref(revision)) is None:
                raise LocalEntryNotFoundError(f"{revision} is not cached")
            return commit
        if revision not in self.branches:
            raise _hub_error(RevisionNotFoundError)
        if record:  # a download by branch into the cache records the branch, as the real client does
            (self.repo / "refs").mkdir(parents=True, exist_ok=True)
            (self.repo / "refs" / revision).write_text(self.branches[revision])
        return self.branches[revision]

    def _copy(self, rel: str, commit: str, local_dir, local_files_only: bool, force: bool = False) -> Path:
        target = (Path(local_dir) if local_dir is not None else self.snapshot(commit)) / rel
        if force or not target.exists():  # like the real client: a file on disk is kept without hashing it
            if local_files_only:
                raise LocalEntryNotFoundError(f"{rel} is not cached")
            if self.fail is not None:
                raise self.fail
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            shutil.copy(self.remote / rel, target)
        return target

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision, local_dir=None, local_files_only=False,
                        cache_dir=None, force_download=False):
        assert cache_dir is None or Path(cache_dir) == self.cache
        assert repo_id == hub.REPO_ID and repo_type == "dataset"
        self.calls.append(("file", filename, revision, local_files_only) + (("force",) if force_download else ()))
        commit = self._commit(revision, local_files_only, record=local_dir is None)
        return str(self._copy(filename, commit, local_dir, local_files_only, force_download))

    def snapshot_download(self, repo_id, *, repo_type, revision, allow_patterns, local_dir=None,
                          local_files_only=False):
        assert repo_id == hub.REPO_ID and repo_type == "dataset"
        self.calls.append(("snapshot", tuple(allow_patterns), revision, local_files_only))
        commit = self._commit(revision, local_files_only, record=local_dir is None)
        for path in sorted(self.remote.rglob("*")):
            rel = path.relative_to(self.remote).as_posix()
            if path.is_file() and hub._selected(rel, allow_patterns):
                self._copy(rel, commit, local_dir, local_files_only)
        return str(Path(local_dir) if local_dir is not None else self.snapshot(commit))

    def try_to_load_from_cache(self, repo_id, filename, *, revision, repo_type):
        commit = revision if hub._COMMIT.fullmatch(revision) else self._cached_ref(revision)
        if commit is None:
            return None
        path = self.snapshot(commit) / filename
        return str(path) if path.is_file() else None

    def dataset_info(self, repo_id, *, revision):
        self.calls.append(("info", revision))
        if self.fail is not None:
            raise self.fail
        return SimpleNamespace(sha=self._commit(revision, False))


@pytest.fixture
def fake_hub(fake_benchmark, tmp_path, monkeypatch):
    fake = FakeHub(fake_benchmark, tmp_path / "cache")
    for name in ("hf_hub_download", "snapshot_download", "try_to_load_from_cache"):
        monkeypatch.setattr(huggingface_hub, name, getattr(fake, name))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(dataset_info=fake.dataset_info))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(fake.cache))
    monkeypatch.delenv("TEXTPREFBENCH_DATA", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return fake


def record(root: Path, revision: str) -> None:
    """The download record `download` writes into a --local-dir, of `revision` and part core."""
    hub._write_source(Path(root), revision, ["core"])


def files_of(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*")
                  if path.is_file() and ".textprefbench" not in path.parts)


def test_download_local_dir(fake_hub, fake_benchmark, tmp_path, capsys):
    local = tmp_path / "local"
    root = hub.download(local_dir=local)
    assert root == local.resolve()
    manifest = json.loads((fake_benchmark / "MANIFEST.json").read_text())["files"]
    expected = sorted(["MANIFEST.json"] + [rel for rel in manifest if hub.part_of(rel) == "core"])
    assert files_of(root) == expected and not (root / "weights").exists()
    assert json.loads((root / hub.SOURCE).read_text()) == {
        "repo": hub.REPO_ID, "revision": hub.TESTED_REVISION, "parts": ["core"],
        "manifest_sha256": fileio.sha256_file(root / "MANIFEST.json"),
        "version": __import__("textprefbench").__version__}
    assert hub.resolved_revision(root) == hub.TESTED_REVISION
    err = capsys.readouterr().err
    assert err.startswith(f"Downloading TextPrefBench {hub.TESTED_REVISION[:7]} (") and str(root) in err
    assert "untested" not in err
    hub.download(local_dir=local, include=["baselines"])  # parts accumulate
    assert json.loads((root / hub.SOURCE).read_text())["parts"] == ["baselines", "core"]
    assert (root / "weights/amazon_x/als-1.npz").is_file()
    assert ("file", "MANIFEST.json", hub.TESTED_REVISION, False, "force") in fake_hub.calls
    capsys.readouterr()
    hub.download(local_dir=local, include=["core"])  # nothing missing: no download line, files checked again
    assert capsys.readouterr().err == ""


def test_download_resolves_branches_once(fake_hub, tmp_path, capsys):
    root = hub.download(revision="dev", local_dir=tmp_path / "local", include=["all"])
    assert ("info", "dev") in fake_hub.calls
    assert {call[2] for call in fake_hub.calls if call[0] in ("file", "snapshot")} == {OTHER}
    assert json.loads((root / hub.SOURCE).read_text())["parts"] == ["baselines", "core", "linking"]
    assert "warning: revision 2222222 is untested" in capsys.readouterr().err
    with pytest.raises(InputError, match="holds revision 2222222, not c7834ca: use another --local-dir"):
        hub.download(local_dir=tmp_path / "local")
    with pytest.raises(InputError, match="has no revision 'nope'"):
        hub.download(revision="nope", local_dir=tmp_path / "other")


def test_download_to_cache(fake_hub):
    root = hub.download()
    assert root == fake_hub.snapshot(hub.TESTED_REVISION) and hub.resolved_revision(root) == hub.TESTED_REVISION
    assert not (root / hub.SOURCE).exists()


def test_download_checks_every_file(fake_hub, fake_benchmark_copy, tmp_path):
    fake_hub.remote = fake_benchmark_copy
    rel = "data/core/amazon_x/history/test.parquet"
    path = fake_benchmark_copy / rel
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(IntegrityError, match=f"{rel} differs from MANIFEST.json: download again with "
                                             f"`textprefbench download --revision {hub.TESTED_REVISION} "
                                             f"--local-dir {tmp_path / 'local'} --include core`"):
        hub.download(local_dir=tmp_path / "local")
    assert not (tmp_path / "local" / hub.SOURCE).exists()


@pytest.mark.parametrize("rel, entry", [("data/core/../../outside.bin", {"bytes": 1, "sha256": "0" * 64}),
                                        ("/etc/outside.bin", {"bytes": 1, "sha256": "0" * 64}),
                                        ("data/core/amazon_x/history/test.parquet", {"bytes": 3})])
def test_bad_manifest_entries_are_refused(fake_benchmark_copy, rel, entry):
    from textprefbench import data

    manifest = json.loads((fake_benchmark_copy / "MANIFEST.json").read_text())
    manifest["files"][rel] = entry
    (fake_benchmark_copy / "MANIFEST.json").write_text(json.dumps(manifest))
    for check in (lambda: data.Benchmark(fake_benchmark_copy),
                  lambda: hub.download(local_dir=fake_benchmark_copy, offline=True)):
        with pytest.raises(IntegrityError, match="is not a benchmark MANIFEST.json"):
            check()


def test_download_offline(fake_hub, tmp_path, monkeypatch):
    """Offline, a download checks the files on disk and never calls the Hub."""
    local = tmp_path / "local"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for where in (None, local):
        with pytest.raises(InputError, match="the network is off: run `textprefbench download` with network"):
            hub.download(local_dir=where)
    cached = hub.download(offline=False)  # an explicit False wins
    hub.download(local_dir=local, offline=False)
    fake_hub.calls.clear()
    assert hub.download() == cached and hub.download(local_dir=local) == local.resolve()
    assert hub.download(revision=hub.TESTED_REVISION, local_dir=local) == local.resolve()
    for revision, message in ((OTHER, "holds revision c7834ca, not 2222222"), ("main", "--revision main cannot be")):
        with pytest.raises(InputError, match=message):
            hub.download(revision=revision, local_dir=local)
    (local / "data/core/amazon_x/history/test.parquet").write_bytes(b"x")
    with pytest.raises(IntegrityError, match="history/test.parquet differs from MANIFEST.json"):
        hub.download(local_dir=local)
    assert fake_hub.calls == []


def test_download_never_replaces_a_dataset_directory(fake_hub, fake_benchmark_copy, tmp_path, monkeypatch):
    """A folder with a MANIFEST.json that no download recorded is refused, unless it is a plain copy of the benchmark
    or an interrupted download; so is a download whose MANIFEST.json changed since."""
    root, manifest = fake_benchmark_copy, fake_benchmark_copy / "MANIFEST.json"
    before = manifest.read_bytes()
    with pytest.raises(InputError, match=f"{root} holds a dataset directory .*: use another --local-dir"):
        hub.download(local_dir=root)
    assert not [call for call in fake_hub.calls if call[0] != "info"] and not (root / hub.SOURCE).exists()
    with monkeypatch.context() as patch:
        patch.setattr("textprefbench.identity.known_manifest", lambda digest: {"revisions": [OTHER]})
        with pytest.raises(InputError, match="holds revision 2222222, not c7834ca: use another --local-dir"):
            hub.download(local_dir=root)
        patch.setattr("textprefbench.identity.known_manifest", lambda digest: {"revisions": [hub.TESTED_REVISION]})
        assert hub.download(local_dir=root) == root.resolve()
    assert hub.resolved_revision(root) == hub.TESTED_REVISION
    manifest.write_bytes(before + b"\n")
    assert hub.resolved_revision(root) is None
    with pytest.raises(InputError, match="holds a dataset directory or a changed download"):
        hub.download(local_dir=root)
    interrupted = tmp_path / "interrupted"
    (interrupted / ".cache" / "huggingface").mkdir(parents=True)
    (interrupted / "MANIFEST.json").write_bytes(before)
    assert hub.download(local_dir=interrupted) == interrupted.resolve()


def test_branch_download_works_offline(fake_hub, capsys):
    root = hub.download(revision="main")
    assert root == fake_hub.snapshot(hub.TESTED_REVISION)
    fake_hub.calls.clear()
    assert hub.locate(revision="main", offline=True) == root == hub.download(revision="main", offline=True)
    assert not fake_hub.calls
    fake_hub.branches["main"] = OTHER  # main moved on
    assert hub.download(revision="main") == fake_hub.snapshot(OTHER)
    assert "untested" in capsys.readouterr().err


@pytest.mark.parametrize("local", [False, True])
def test_advice_for_a_damaged_file_repairs_it(fake_hub, tmp_path, local):
    """A file changed after its download is refused offline (nothing to fetch it from), and the command check_file
    names, with the folder of a --local-dir download and the part of the file, fetches it again: the Hub client keeps
    files on disk without hashing them."""
    from textprefbench import data

    local_dir = tmp_path / "local" if local else None
    root = hub.download(local_dir=local_dir, include=["core", "baselines"])
    for rel in ("data/core/amazon_x/history/test.parquet", "weights/amazon_x/als-1.npz"):
        good = (root / rel).read_bytes()
        (root / rel).unlink()  # a cache snapshot holds links to blobs: replace the file, as an edit would
        (root / rel).write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        with pytest.raises(IntegrityError, match="differs from MANIFEST.json") as raised:
            data.Benchmark(root).file(rel)
        where = f" --local-dir {root}" if local else ""
        assert str(raised.value).endswith(f"`textprefbench download --revision {hub.TESTED_REVISION}{where} "
                                          f"--include {hub.part_of(rel)}`")
        with pytest.raises(IntegrityError, match="differs from MANIFEST.json"):
            hub.download(local_dir=local_dir, include=[hub.part_of(rel)], offline=True)
        fake_hub.calls.clear()
        hub.download(local_dir=local_dir, include=[hub.part_of(rel)])  # the advised command
        assert (root / rel).read_bytes() == good
        forced = ("MANIFEST.json", rel) if local else (rel,)  # a cache snapshot's MANIFEST.json is its commit's
        assert [call for call in fake_hub.calls if call[-1] == "force"] == [
            ("file", name, hub.TESTED_REVISION, False, "force") for name in forced]
        data.Benchmark(root).file(rel)


TransportError = type("TransportError", (Exception,), {"__module__": "httpx"})  # recent clients': no OSError


def _hub_failures():
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    stopped = "download from the Hugging Face Hub failed \\({}: .*{}\\): check the network and rerun"
    return [
        (_hub_error(RepositoryNotFoundError), InputError, f"{hub.REPO_ID} was not found or is not accessible: check"),
        (EntryNotFoundError("no such file"), InputError, "lacks a file this textprefbench reads: use the tested"),
        (OSError(errno.ENOSPC, "full", "/x/blob"), RunStopped, "cannot store the benchmark files .*: free some space"),
        (PermissionError(errno.EACCES, "denied"), InputError, "cannot store the benchmark files .*: fix the perm"),
        *[(failure, RunStopped, stopped.format(type(failure).__name__, text)) for failure, text in (
            (_hub_error(HfHubHTTPError, 503), "for the test"), (OSError("connection reset"), "connection reset"),
            (OSError(errno.ECONNRESET, "Connection reset by peer"), "Connection reset by peer"),
            (TransportError("connection refused"), "connection refused"),
            (LocalEntryNotFoundError("cannot reach the Hub"), "cannot reach the Hub"),
            (RuntimeError("Task error: CAS Client Error"), "CAS Client Error"))],  # hf_xet's failed transfer
        (TypeError("a changed signature"), TypeError, "a changed signature"),  # bugs propagate
    ]


@pytest.mark.parametrize("failure, error, match", _hub_failures())
def test_hub_failures(fake_hub, tmp_path, failure, error, match):
    """Failures that rerunning does not fix are InputError naming the fix; a failed transfer is RunStopped."""
    fake_hub.fail = failure
    for revision in (hub.TESTED_REVISION, "main"):
        with pytest.raises(error, match=match):
            hub.download(revision=revision, local_dir=tmp_path / "local")
    assert not (tmp_path / "local" / hub.SOURCE).exists()


def test_a_complete_cache_needs_no_hub(fake_hub):
    root = hub.download()
    fake_hub.fail = OSError("connection refused")
    assert hub.download() == root


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


REAL_HUB_SCRIPT = """
import json, sys, tempfile, time
from pathlib import Path
time.sleep = lambda seconds: None  # huggingface_hub's retries, without the waits
import fakes
from textprefbench import hub
from textprefbench.errors import RunStopped
full = fakes.make_dataset_dir(Path(tempfile.mkdtemp()) / "data", datasets=["amazon_x"], baselines=False,
                              linking=False)  # every file on disk, which the Hub client then returns
(full / ".cache" / "huggingface").mkdir(parents=True)  # as an interrupted download leaves it
results = []
for revision in ("main", hub.TESTED_REVISION):
    for local in (None, tempfile.mkdtemp(), full):
        try:
            hub.download(revision=revision, local_dir=local)
            results.append("no error")
        except RunStopped as error:
            results.append("RunStopped: " + str(error))
        except Exception as error:
            results.append(f"{type(error).__module__}.{type(error).__name__}: {error}")
print(json.dumps(results + [(full / hub.SOURCE).exists()]))
"""


def test_network_failure_with_the_real_huggingface_hub(tmp_path, loopback_only):
    """The installed huggingface_hub, against an endpoint that refuses connections: RunStopped for a branch and a
    commit, without local_dir and with an empty or full one, which gets no record (a subprocess: the endpoint is read
    at import)."""
    result = run_script(REAL_HUB_SCRIPT, cwd=tmp_path,
                        drop=("HF_HUB_OFFLINE", "TEXTPREFBENCH_DATA", "HF_HUB_CACHE", "HF_DATASETS_CACHE"),
                        HF_HOME=str(tmp_path / "hf"), HF_ENDPOINT=f"http://127.0.0.1:{_closed_port()}",
                        TMPDIR=str(tmp_path), HF_HUB_DISABLE_TELEMETRY="1")
    assert result.returncode == 0, result.stderr[-2000:]
    *results, recorded = json.loads(result.stdout.splitlines()[-1])
    assert len(results) == 6 and not recorded
    for outcome in results:
        assert outcome.startswith("RunStopped: download from the Hugging Face Hub failed ("), outcome


def test_parts():
    with pytest.raises(InputError, match="unknown part weights: use core, baselines, linking or all"):
        hub.download(include=["weights"])
    assert hub._parts(["linking", "core"])[0] == ["core", "linking"] and hub._parts("all")[0] == list(hub.PARTS)
    assert hub.part_of("data/core/x/candidates/test.parquet") == "core"
    assert hub.part_of("linking/keys/x/user_order_test.npy") == "core"
    assert hub.part_of("linking/keys/x/item_keys.bin") == "linking"
    assert hub.part_of("predictions/x/luna.parquet") == "baselines" and hub.part_of("README.md") is None


def test_locate_order(fake_hub, fake_benchmark, tmp_path, monkeypatch, capsys):
    assert hub.locate(fake_benchmark) == fake_benchmark.resolve()
    with pytest.raises(InputError, match="--data .* holds no MANIFEST.json"):
        hub.locate(tmp_path)
    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(fake_benchmark))
    assert hub.locate() == fake_benchmark.resolve() and not fake_hub.calls
    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(tmp_path))
    with pytest.raises(InputError, match="TEXTPREFBENCH_DATA .* holds no MANIFEST.json"):
        hub.locate()
    monkeypatch.delenv("TEXTPREFBENCH_DATA")
    with pytest.raises(InputError, match="not in the Hugging Face cache and the network is off"):
        hub.locate(offline=True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(InputError, match="network is off"):
        hub.locate()
    monkeypatch.delenv("HF_HUB_OFFLINE")
    root = hub.locate()  # not cached: downloaded
    assert root == fake_hub.snapshot(hub.TESTED_REVISION) and any(c[0] == "snapshot" for c in fake_hub.calls)
    fake_hub.calls.clear()
    assert hub.locate() == root and not fake_hub.calls  # cached commit: no network
    with pytest.raises(InputError, match=r"run `textprefbench download --revision main` with network"):
        hub.locate(revision="main", offline=True)  # a download by commit does not tell which commit main is
    assert not fake_hub.calls
    capsys.readouterr()
    hub.locate(revision=OTHER)
    assert "untested" in capsys.readouterr().err


def test_a_given_revision_must_be_the_folders(fake_hub, fake_benchmark_copy, monkeypatch):
    """--revision with --data or TEXTPREFBENCH_DATA is checked against the folder, never ignored."""
    root = fake_benchmark_copy
    with pytest.raises(InputError, match=f"--revision {OTHER} does not apply to --data .*, which records no revision"):
        hub.locate(root, revision=OTHER)
    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(root))
    with pytest.raises(InputError, match="--revision main does not apply to TEXTPREFBENCH_DATA"):
        hub.locate(revision="main")
    assert hub.locate() == root.resolve()
    with pytest.raises(InputError, match=f"--revision {hub.TESTED_REVISION} does not apply to TEXTPREFBENCH_DATA"):
        hub.locate(revision=hub.TESTED_REVISION)
    record(root, OTHER)
    assert hub.locate(revision=OTHER) == root.resolve()
    assert hub.locate(revision="dev") == root.resolve()  # a branch, resolved online
    with pytest.raises(InputError, match="TEXTPREFBENCH_DATA .* holds revision 2222222, not main: leave out "
                                         "--revision, or pass a download of main"):
        hub.locate(revision="main")
    with pytest.raises(InputError, match="offline, --revision dev cannot be checked against TEXTPREFBENCH_DATA"):
        hub.locate(revision="dev", offline=True)
    (root / hub.SOURCE).unlink()  # a plain copy of a known MANIFEST.json
    monkeypatch.setattr("textprefbench.identity.known_manifest", lambda digest: {"revisions": ["3" * 40, OTHER]})
    assert hub.locate(revision=OTHER, offline=True) == root.resolve()


def test_resolved_revision(tmp_path):
    snapshot = tmp_path / hub.CACHE_FOLDER / "snapshots" / OTHER
    snapshot.mkdir(parents=True)
    assert hub.resolved_revision(snapshot) == OTHER
    other_repo = tmp_path / "datasets--someone--else" / "snapshots" / OTHER
    other_repo.mkdir(parents=True)
    assert hub.resolved_revision(other_repo) is None and hub.resolved_revision(tmp_path) is None
    (tmp_path / "MANIFEST.json").write_text('{"files": {}}')
    record(tmp_path, OTHER)
    assert hub.resolved_revision(tmp_path) == OTHER


def test_check_file(tmp_path, monkeypatch):
    """The size each time, the SHA-256 once while the file stays the same."""
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    os.utime(path, (time.time() - 60,) * 2)
    good = {"bytes": 3, "sha256": fileio.sha256_file(path)}
    opened, real = [], open
    monkeypatch.setattr("builtins.open", lambda *args, **kw: opened.append(args[0]) or real(*args, **kw))
    assert hub.check_file(tmp_path, "a.bin", good) == path == hub.check_file(tmp_path, "a.bin", good)
    assert opened == [path]
    for entry in ({**good, "bytes": 7}, {**good, "sha256": "0" * 64}):
        with pytest.raises(IntegrityError, match="a.bin differs from MANIFEST.json: copy it again from where"):
            hub.check_file(tmp_path, "a.bin", entry)
    path.write_bytes(b"abd")
    with pytest.raises(IntegrityError, match="a.bin differs from MANIFEST.json"):
        hub.check_file(tmp_path, "a.bin", good)
    with pytest.raises(InputError, match="b.bin is missing from"):
        hub.check_file(tmp_path, "b.bin", good)


def test_fetch_only_for_downloads(tmp_path):
    assert hub.fetch(tmp_path, "weights/x/als-1.npz", hub.TESTED_REVISION) is None


def test_is_offline(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert not hub.is_offline() and hub.is_offline(True) and not hub.is_offline(False)
    for value, expected in (("1", True), ("true", True), ("ON", True), ("0", False), ("", False)):
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
        assert hub.is_offline() is expected and hub.is_offline(False) is False
