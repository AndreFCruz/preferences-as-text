"""sources.py on a synthetic download and its fake upstream files (`fakes.make_raw_sources`); no network."""
import errno
import gzip
import io
import json
import os
import re
import shutil
import socket
import stat
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import fakes
import numpy as np
import pytest

from textprefbench import data, datasets, fileio, sources
from textprefbench.errors import InputError, IntegrityError, RunStopped
from textprefbench.link import keys


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    return data.Benchmark(fakes.make_dataset_dir(tmp_path_factory.mktemp("sources") / "bench"))


@pytest.fixture(scope="module")
def raw_files(bench, tmp_path_factory):
    """The fake upstream files and their archives (read only: tests copy them)."""
    return fakes.make_raw_sources(tmp_path_factory.mktemp("upstream") / "raw", bench.root, archives=True)


@pytest.fixture
def raw(raw_files, tmp_path):
    """A writable copy of the fake upstream files without archives."""
    copy = tmp_path / "raw"
    shutil.copytree(raw_files, copy, ignore=shutil.ignore_patterns("*.gz"))
    return copy


def archive_only(bench, raw_files, raw, source, *, copy=True):
    """(Sources, the first items file of `<source>_x`, its archive name, `raw/<source>`), the folder created with only
    that archive in it (empty if not `copy`)."""
    listed = sources.Sources(bench)
    f = listed.files_for(f"{source}_x", "items")[0]
    archive = f.url.rsplit("/", 1)[1]
    folder = raw / source
    folder.mkdir(parents=True)
    if copy:
        shutil.copy(raw_files / source / archive, folder / archive)
    return listed, f, archive, folder


def counting(monkeypatch):
    """Count the SHA-256 computations of upstream files."""
    calls = []
    original = fileio.sha256_file

    def sha256_file(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(fileio, "sha256_file", sha256_file)
    return calls


# --- the sources list ------------------------------------------------------------------------------------------


def check_source_selection(listed):
    """Ported from the benchmark's tests: every file belongs to one source and is used; reviews are part of a rebuild
    and are the union of the per-split selections; only Amazon files have a Hub mirror."""
    used = set()
    for dataset, spec in listed.datasets.items():
        assert set(spec["reviews"]) <= set(spec["rebuild"])
        per_split = set().union(*({f.name for f in listed.files_for(dataset, "reviews", split)}
                                  for split in datasets.SPLITS))
        assert per_split == set(spec["reviews"]) == {f.name for f in listed.files_for(dataset, "reviews")}
        for f in listed.files_for(dataset, "rebuild"):
            assert (f.hub_path is not None) == dataset.startswith("amazon_")
            assert listed.source_of(f) == datasets.source_of(dataset)
            used.add(f.name)
    assert used == set(listed.files)


def test_source_selection(bench):
    check_source_selection(sources.Sources(bench))


@pytest.mark.benchmark
def test_real_source_selection(benchmark_root):
    listed = sources.Sources(data.Benchmark(benchmark_root))
    check_source_selection(listed)
    test = {f.name for f in listed.files_for("amazon_toys_games", "reviews", "test")}
    train = {f.name for f in listed.files_for("amazon_toys_games", "reviews", "train")}
    assert "Movies_and_TV.jsonl" not in test and "Movies_and_TV.jsonl" in train
    assert len(listed.files) == 24
    assert round(sum(f.bytes for f in listed.files.values()) / 1e9, 1) == 128.5  # GB uncompressed


def test_files_for_tasks(bench):
    listed = sources.Sources(bench)
    for dataset in bench.datasets:
        names = {task: [f.name for f in listed.files_for(dataset, task)] for task in sources.TASKS}
        assert names["items"] == sorted(keys.item_lines(bench, dataset))
        assert set(names["profiler-inputs"]) == set(names["items"]) | set(names["reviews"])
        assert set(names["profiler-inputs"]) <= set(names["rebuild"])
        assert all(names[task] == sorted(names[task]) for task in sources.TASKS)  # deterministic order
        test = {f.name for f in listed.files_for(dataset, "profiler-inputs", "test")}
        assert test == set(names["items"]) | {f.name for f in listed.files_for(dataset, "reviews", "test")}


@pytest.mark.parametrize("args, message", [
    (("amazon_x", "pool"), "unknown link task"),
    (("amazon_x", "items", "test"), "--split applies"),
    (("amazon_x", "rebuild", "train"), "--split applies"),
    (("amazon_x", "reviews", "validation"), "unknown split"),
    (("amazon_y", "items"), "lists no sources for 'amazon_y'"),
])
def test_files_for_refusals(bench, args, message):
    with pytest.raises(InputError, match=message):
        sources.Sources(bench).files_for(*args)


def test_url_mirrors(bench):
    listed = sources.Sources(bench)
    amazon = listed.files_for("amazon_x", "items")[0]
    goodreads = listed.files_for("goodreads_x", "items")[0]
    assert listed.url(amazon) == amazon.url
    assert listed.url(amazon, "hub") == sources.HUB_MIRROR + amazon.hub_path
    assert sources.HUB_MIRROR.endswith(f"/resolve/{sources.HUB_COMMIT}/")  # a commit, not a branch that may move
    assert listed.url(goodreads, "hub") == goodreads.url  # no mirror for Goodreads
    with pytest.raises(InputError, match="unknown mirror"):
        listed.url(amazon, "s3")


def test_sources_json_checked_against_manifest(bench, tmp_path):
    root = shutil.copytree(bench.root, tmp_path / "bench")
    path = root / sources.SOURCES_JSON
    path.write_text(path.read_text() + " ")
    with pytest.raises(IntegrityError, match="differs from MANIFEST.json"):
        sources.Sources(data.Benchmark(root))


# --- checks and the verified cache -----------------------------------------------------------------------------


def test_prepare_checks_once_and_caches(bench, raw, monkeypatch, capsys):
    listed = sources.Sources(bench)
    f = listed.files_for("goodreads_x", "items")[0]
    calls = counting(monkeypatch)
    path = listed.prepare(raw, f, download=False, mirror="ucsd")
    assert path == raw / "goodreads" / f.name and len(calls) == 1
    assert "SHA-256 OK" in capsys.readouterr().err
    listed.prepare(raw, f, download=False, mirror="ucsd")
    listed.path(raw, f.name)
    assert len(calls) == 1 and capsys.readouterr().err == ""  # once per process
    cache = json.loads((raw / sources.VERIFIED).read_text())
    assert cache[f"goodreads/{f.name}"]["sha256"] == f.sha256
    monkeypatch.setattr(fileio, "_digests", {})  # a new process reads the cache
    listed.prepare(raw, f, download=False, mirror="ucsd")
    assert len(calls) == 1
    listed.prepare(raw, f, download=False, mirror="ucsd", recheck=True)
    assert len(calls) == 2


def test_changed_source_refused(bench, raw):
    """Ported: a source whose bytes change after a check is refused (same size, new mtime)."""
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    path = listed.prepare(raw, f, download=False, mirror="ucsd")
    body = bytearray(path.read_bytes())
    body[-3] = ord("0") if body[-3] != ord("0") else ord("1")
    path.write_bytes(bytes(body))
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10 ** 9))
    with pytest.raises(IntegrityError, match="differs from sources.json .size or SHA-256.: delete it"):
        listed.prepare(raw, f, download=False, mirror="ucsd")
    path.write_bytes(bytes(body[:-1]))
    with pytest.raises(IntegrityError, match="differs from sources.json .size or SHA-256."):
        listed.prepare(raw, f, download=False, mirror="ucsd")


def test_read_only_raw_folder(bench, raw):
    listed = sources.Sources(bench)
    f = listed.files_for("goodreads_x", "items")[0]
    raw.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert listed.prepare(raw, f, download=False, mirror="ucsd").is_file()
        assert not (raw / sources.VERIFIED).exists()
    finally:
        raw.chmod(stat.S_IRWXU)


def test_missing_source(bench, tmp_path):
    f = sources.Sources(bench).files_for("goodreads_x", "items")[0]
    with pytest.raises(InputError, match="is missing: supply it or .*--download"):
        sources.Sources(bench).prepare(tmp_path, f, download=False, mirror="ucsd")


def test_gzip_archive_extracted(bench, raw_files, tmp_path):
    """Ported: an archive next to the missing file is extracted and checked, after a killed extraction too."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon")
    (folder / (f.name + ".extracting")).write_bytes(b"partial")
    path = listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
    assert path.read_bytes() == (raw_files / "amazon" / f.name).read_bytes()
    assert sorted(p.name for p in folder.iterdir()) == sorted([archive, f.name])
    header = gzip.compress(b"")[:10]
    for damaged in (header, header + b"\x07" + bytes(20)):  # cut short; a damaged deflate stream (zlib.error)
        path.unlink(missing_ok=True)
        (folder / archive).write_bytes(damaged)
        with pytest.raises(IntegrityError, match="not a complete gzip archive .*: delete it and rerun with --download"):
            listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
        assert sorted(p.name for p in folder.iterdir()) == [archive]
    (folder / archive).write_bytes(gzip.compress(b'{"other": 1}\n'))
    with pytest.raises(IntegrityError, match="differs from sources.json .* delete it .and its archive."):
        listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_upstream_files_are_private(bench, raw_files, tmp_path, monkeypatch):
    """New files are 0600 whatever the umask, and never go to a folder of a clone that git does not ignore."""
    clone = fakes.make_clone(tmp_path / "clone", ["/sources/"])
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    archive = f.url.rsplit("/", 1)[1]
    monkeypatch.setattr(sources, "_open", Server((raw_files / "amazon" / archive).read_bytes(), 50))
    with pytest.raises(InputError, match="not ignored by git"):
        listed.prepare(clone / "visible", f, download=True, mirror="ucsd")
    previous = os.umask(0o022)
    try:
        path = listed.prepare(clone / "sources", f, download=True, mirror="ucsd")
    finally:
        os.umask(previous)
    assert {stat.S_IMODE(found.stat().st_mode) for found in (path, path.with_name(archive))} == {0o600}


def test_concurrent_extractions(bench, raw_files, tmp_path):
    """Processes that need one file take turns: one extracts it, the others find it."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd"), range(4)))
    assert (folder / f.name).read_bytes() == (raw_files / "amazon" / f.name).read_bytes()
    assert sorted(p.name for p in folder.iterdir()) == sorted([archive, f.name])


# --- downloads -------------------------------------------------------------------------------------------------


class Server:
    """A fake https server: serves `body` in pieces of `step` bytes and records the Range headers."""

    def __init__(self, body: bytes, step: int, ranges: bool = True):
        self.body, self.step, self.ranges, self.headers, self.urls = body, step, ranges, [], []

    def __call__(self, request):
        self.urls.append(request.full_url)
        header = request.get_header("Range")
        self.headers.append(header)
        start = int(header[6:-1]) if header and self.ranges else 0
        stream = io.BytesIO(self.body[start:start + self.step])
        stream.status = 206 if start else 200
        stream.headers = {}
        return stream


URL = "https://example.org/test.gz"


@pytest.mark.parametrize("part, server, headers, saved", [
    (None, Server(b"abcdefg", 3), [None, "bytes=3-", "bytes=6-"], [0, 3, 6]),  # ported from the benchmark's tests
    (b"ab", Server(b"abcdefg", 7, ranges=False), ["bytes=2-"], [2]),  # a server without ranges: restarted
    (b"abcdefg", Server(b"", 1), [], []),  # complete: only moved
])
def test_downloads_resume(monkeypatch, tmp_path, capsys, part, server, headers, saved):
    if part is not None:
        (tmp_path / "test.gz.part").write_bytes(part)
    monkeypatch.setattr(sources, "_open", server)
    sources._download(URL, tmp_path / "test.gz", 7, "")
    assert (tmp_path / "test.gz").read_bytes() == b"abcdefg" and server.headers == headers
    assert capsys.readouterr().err.splitlines() == [f"Downloading {URL} ({n} of 7 bytes saved)" for n in saved]
    assert os.listdir(tmp_path) == ["test.gz"]


def test_a_part_that_cannot_be_written_is_no_network_failure(monkeypatch, tmp_path, readonly_dir):
    """The error says what to fix, unlike a network failure."""
    monkeypatch.setattr(sources, "_open", Server(b"abcdefg", 7))
    locked, protected = readonly_dir
    if protected:
        with pytest.raises(InputError, match="cannot write .*: choose a --raw folder you can write"):
            sources._download(URL, locked / "test.gz", 7, "")

    class FullDisk(io.RawIOBase):
        def write(self, block):
            raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(RunStopped, match="cannot write .*: free some space, then rerun the command to resume"):
        sources._receive(URL, FullDisk(), 0, 7, tmp_path / "test.gz.part", "")


class Unranged(Server):
    """A server that ignores ranges and may announce the file's length (Content-Length)."""

    def __init__(self, body: bytes, length: int | None = None):
        super().__init__(body, len(body), ranges=False)
        self.length = length

    def __call__(self, request):
        stream = super().__call__(request)
        stream.headers = {} if self.length is None else {"Content-Length": str(self.length)}
        return stream


def failing(make):
    """An opener whose requests raise make(request)."""
    def fail(request):
        raise make(request)
    return fail


def http_error(code: int, reason: str):
    return failing(lambda request: urllib.error.HTTPError(request.full_url, code, reason, {}, None))


OTHER_SIZE = f"^{URL} is not the file of 7 bytes that sources.json records: do that$"
GONE = f"^{URL} is not served \\(HTTP {{}} {{}}\\): do that$"
RERUN = f"^downloading {URL} failed \\({{}}\\): rerun the command to resume$"


@pytest.mark.parametrize("server, part, error, match", [
    (Unranged(b"abcdefgh"), None, InputError, OTHER_SIZE),
    (Unranged(b"abcdefgh", 8), None, InputError, OTHER_SIZE),  # announced: no bytes read
    (Server(b"abc", 3), b"abc", RunStopped, "^no data from .* at byte 3: rerun the command later to resume$"),
    (failing(lambda request: urllib.error.URLError("no route")), None, RunStopped,
     RERUN.format("URLError: <urlopen error no route>")),
    # a file the server refuses for good (moved, removed, forbidden) is not worth a rerun: the error says what else
    # to do; a server error, a timeout or a rate limit still says to rerun
    *[(http_error(code, reason), None, InputError, GONE.format(code, reason))
      for code, reason in ((404, "Not Found"), (403, "Forbidden"), (410, "Gone"))],
    *[(http_error(code, reason), None, RunStopped, RERUN.format(f"HTTP {code} {reason}"))
      for code, reason in ((503, "Service Unavailable"), (429, "Too Many Requests"), (408, "Request Timeout"))],
])
def test_download_failures(monkeypatch, tmp_path, server, part, error, match):
    if part is not None:
        (tmp_path / "test.gz.part").write_bytes(part)
    monkeypatch.setattr(sources, "_open", server)
    with pytest.raises(error, match=match):
        sources._download(URL, tmp_path / "test.gz", 7, "do that")
    assert not (tmp_path / "test.gz").exists()


@pytest.mark.parametrize("mirror", ["ucsd", "hub"])
def test_a_file_the_mirror_no_longer_serves_names_the_other_ways(bench, monkeypatch, tmp_path, mirror):
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    monkeypatch.setattr(sources, "_open", http_error(404, "Not Found"))
    advice = (f"supply the uncompressed {f.name} in {tmp_path / 'amazon'}, or rerun with --mirror hub"
              if mirror == "ucsd" else "rerun with --mirror ucsd, which downloads it from the publisher")
    with pytest.raises(InputError, match=re.escape(f"is not served (HTTP 404 Not Found): {advice}") + "$"):
        listed.prepare(tmp_path, f, download=True, mirror=mirror)


@pytest.mark.parametrize("mirror", ["ucsd", "hub"])
def test_prepare_downloads(bench, raw_files, monkeypatch, tmp_path, mirror):
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    body = (raw_files / "amazon" / f.name).read_bytes()
    (tmp_path / "amazon").mkdir()
    other = f.name if mirror == "ucsd" else f.url.rsplit("/", 1)[1]
    (tmp_path / "amazon" / f"{other}.part").write_bytes(b"left by the other mirror")
    server = Server(body if mirror == "hub" else (raw_files / "amazon" / f.url.rsplit("/", 1)[1]).read_bytes(), 50)
    monkeypatch.setattr(sources, "_open", server)
    path = listed.prepare(tmp_path, f, download=True, mirror=mirror)
    assert path.read_bytes() == body
    assert set(server.urls) == {listed.url(f, mirror)}
    assert not list(path.parent.glob("*.part")) and not list(path.parent.glob("*.lock"))


def test_hub_mirror_uses_an_archive_already_there(bench, raw_files, monkeypatch, tmp_path):
    """With the file's archive in the raw folder, nothing is downloaded, whatever the mirror."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path, "amazon")

    def refuse(request):
        raise AssertionError(f"downloaded {request.full_url}")

    monkeypatch.setattr(sources, "_open", refuse)
    path = listed.prepare(tmp_path, f, download=True, mirror="hub")
    assert path.read_bytes() == (raw_files / "amazon" / f.name).read_bytes()


# --- line access -----------------------------------------------------------------------------------------------


def test_read_lines_and_selected(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b"".join(json.dumps({"n": n}).encode() + b"\n" for n in range(1, 11)))
    encoded = np.array([2 * 8 + 0, 1 * 8 + 3, 5 * 8 + 1], dtype=np.uint32)  # lines 2, 3 and 8
    assert [(rank, r["n"]) for rank, r in sources.read_lines(path, encoded)] == [(0, 2), (3, 3), (1, 8)]
    assert [(line, r["n"]) for line, r in sources.read_selected(path, [1, 4, 10])] == [(1, 1), (4, 4), (10, 10)]
    with pytest.raises(IntegrityError, match="ends before line 11"):
        list(sources.read_lines(path, np.array([11 * 8], dtype=np.uint32)))
    with pytest.raises(IntegrityError, match="invalid"):
        list(sources.read_lines(path, np.array([3], dtype=np.uint32)))
    with pytest.raises(IntegrityError, match="repeats or goes back"):
        list(sources.read_selected(path, [4, 4]))
    with pytest.raises(IntegrityError, match="ends before line 12"):
        list(sources.read_selected(path, [12]))
    path.write_bytes(b"[1]\n")
    with pytest.raises(IntegrityError, match="not a JSON object"):
        list(sources.read_selected(path, [1]))


@pytest.mark.parametrize("reply", [
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n400\r\n" + b"x" * 100,  # cut inside a chunk
    b"garbage\r\n\r\n",  # not a status line
])
def test_a_broken_http_response_is_resumable(loopback_only, tmp_path, reply):
    """http.client's own errors (IncompleteRead, BadStatusLine) are not OSErrors: they too say to rerun, which
    resumes from the bytes saved."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve():
        connection, _ = listener.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(reply)

    threading.Thread(target=serve, daemon=True).start()
    try:
        with pytest.raises(RunStopped, match=r"^downloading http://127\.0\.0\.1:\d+/f failed \((IncompleteRead|"
                                             r"BadStatusLine): .*\): rerun the command to resume$"):
            sources._download(f"http://127.0.0.1:{listener.getsockname()[1]}/f", tmp_path / "f", 1024, "")
    finally:
        listener.close()
