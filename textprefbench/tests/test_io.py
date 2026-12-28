import errno
import hashlib
import json
import os
import shutil
import socket
import stat
import time
from concurrent.futures import ThreadPoolExecutor

import fakes
import pytest

from textprefbench import fileio
from textprefbench.errors import InputError, RunStopped


def test_sha256_file_streams_large_files(tmp_path):
    data = bytes(range(256)) * (3 * fileio.BLOCK // 256 + 7)
    path = tmp_path / "f.bin"
    path.write_bytes(data)
    assert fileio.sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_write_json_atomic_format_and_replace(tmp_path):
    path = tmp_path / "sub" / "run.json"
    fileio.write_json_atomic(path, {"b": 1, "a": [1, 2]})
    assert path.read_text() == '{\n "b": 1,\n "a": [\n  1,\n  2\n ]\n}\n'
    fileio.write_json_atomic(path, {"c": "é"})
    assert json.loads(path.read_text()) == {"c": "é"}
    assert [p.name for p in path.parent.iterdir()] == ["run.json"]  # no temporary left


def test_write_json_atomic_keeps_old_content_on_failure(tmp_path):
    path = tmp_path / "run.json"
    fileio.write_json_atomic(path, {"a": 1})
    with pytest.raises(TypeError):
        fileio.write_json_atomic(path, {"a": object()})
    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]


def test_claim_json_creates_once(tmp_path):
    path = tmp_path / "a" / "claim.json"
    assert fileio.claim_json(path, {"n": 1}) is True
    assert fileio.claim_json(path, {"n": 2}) is False
    assert json.loads(path.read_text()) == {"n": 1}
    assert [p.name for p in path.parent.iterdir()] == ["claim.json"]


def test_iter_jsonl_ignores_partial_last_line(tmp_path):
    path = tmp_path / "answers.jsonl"
    assert list(fileio.iter_jsonl(path)) == []
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": ')
    assert list(fileio.iter_jsonl(path)) == [{"a": 1}, {"a": 2}]
    path.write_text('{"a": 1}\n')
    assert list(fileio.iter_jsonl(path)) == [{"a": 1}]
    path.write_text('{"a": 1}')
    assert list(fileio.iter_jsonl(path)) == []


@pytest.mark.parametrize("content, expected", [
    (b'{"a": 1}\n{"a": 2', b'{"a": 1}\n'),
    (b'{"a": 1}\n', b'{"a": 1}\n'),
    (b'{"a": ', b""),
    (b"", b""),
])
def test_appending_cuts_an_incomplete_line(tmp_path, content, expected):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(content)
    with fileio.append_private([path]) as (file,):
        assert path.read_bytes() == expected
        file.write("{}\n")
    assert path.read_bytes() == expected + b"{}\n"


def test_appending_cuts_an_incomplete_line_spanning_blocks(tmp_path):
    path = tmp_path / "answers.jsonl"
    complete = b'{"a": 1}\n' * 1000
    path.write_bytes(complete + b"x" * (2 * fileio.BLOCK + 5))
    with fileio.append_private([path]):
        pass
    assert path.read_bytes() == complete


def test_lock(tmp_path, capsys):
    """One holder at a time, without hard links; a waiter names the holder once and gives up at its timeout, and the
    lock of a process that is gone is taken over at once."""
    path = tmp_path / "LOCK"
    with fileio.lock(path, timeout=0):
        assert json.loads(path.read_text())["pid"] == os.getpid()
        message = f"{path} is held by process {os.getpid()} on {socket.gethostname()}: wait for it to finish, or delete"
        with pytest.raises(InputError, match=message), fileio.lock(path, timeout=0.3, waiting="Waiting"):
            pass
        assert capsys.readouterr().err.count(f"Waiting: {message}") == 1 and path.exists()
    assert not path.exists()
    path.write_text(json.dumps(fileio.lock_owner() | {"pid": fakes.dead_pid()}))
    with fileio.lock(path, timeout=0):
        assert json.loads(path.read_text())["pid"] == os.getpid()
    assert os.listdir(tmp_path) == []


def test_threads_take_turns_at_a_lock(tmp_path):
    inside, most = [], []

    def enter(k):
        with fileio.lock(tmp_path / "LOCK", timeout=30):
            inside.append(k)
            time.sleep(0.02)
            most.append(len(inside))
            inside.remove(k)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(enter, range(4)))
    assert most == [1] * 4


def test_a_lock_on_a_full_disk_is_not_left_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(fileio, "_dumps", lambda owner: fakes.full_disk(tmp_path / "LOCK"))
    with pytest.raises(OSError, match="No space left"), fileio.lock(tmp_path / "LOCK", timeout=0):
        pass
    assert os.listdir(tmp_path) == []


def test_holder_gone_only_in_this_host_and_pid_namespace():
    """A dead pid means a gone holder only on this host and PID namespace: in a container or batch job of the same host
    name, another namespace's pids mean nothing here. A live pid a later process took (another start time) is gone."""
    here = {"host": socket.gethostname(), "pid_namespace": fileio.pid_namespace()}
    assert fileio.holder_gone(here | {"pid": fakes.dead_pid()})
    assert not fileio.holder_gone(here | {"pid": os.getpid()})
    assert not fileio.holder_gone(fileio.lock_owner())
    assert not fileio.holder_gone(here | {"pid": fakes.dead_pid(), "host": "elsewhere"})
    for pid in ("1", True, 0, -5, None):
        assert not fileio.holder_gone(here | {"pid": pid})
    if fileio.pid_namespace() is not None:
        assert not fileio.holder_gone(here | {"pid": fakes.dead_pid(), "pid_namespace": "pid:[1]"})
        assert not fileio.holder_gone({"host": socket.gethostname(), "pid": fakes.dead_pid()})  # names no namespace
    if fileio.process_start(os.getpid()) is not None:
        assert fileio.holder_gone(here | {"pid": os.getpid(), "process_start": fileio.process_start(os.getpid()) + 1})


def test_content_key_waits_until_a_file_is_settled(tmp_path):
    """No key while the timestamp of a just-written file may still be shared by its next version; afterwards one
    that changes with the size, mtime, inode or ctime."""
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert fileio.content_key(path, path.stat()) is None
    os.utime(path, (time.time() - 60,) * 2)
    key = fileio.content_key(path, path.stat())
    assert key == fileio.content_key(path, path.stat()) and key[:2] == (str(path), 3)
    replacement = tmp_path / "g"
    replacement.write_bytes(b"abd")
    os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
    os.replace(replacement, path)  # an atomic replace with the same size and mtime: another inode
    assert fileio.content_key(path, path.stat()) != key


def test_digest_once(tmp_path):
    """A settled file is read once, by each digest function, until it changes."""
    path, read = tmp_path / "f", []

    def digest(path):
        read.append(path)
        return path.read_text()

    path.write_text("abc")
    assert [fileio.digest_once(path, digest) for _ in range(2)] == ["abc"] * 2 and len(read) == 2  # just written
    os.utime(path, (time.time() - 60,) * 2)
    assert [fileio.digest_once(path, digest) for _ in range(2)] == ["abc"] * 2 and len(read) == 3
    assert fileio.digest_once(path, fileio.sha256_file) == hashlib.sha256(b"abc").hexdigest()
    path.write_text("abd")
    assert fileio.digest_once(path, digest) == "abd"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_private_writes_go_only_where_git_ignores_them(tmp_path):
    """In a clone of the repository, a private file goes only where git ignores the file itself (a file named as an
    ignored folder, `/scores/`, is not); another git work tree is not checked."""
    clone = fakes.make_clone(tmp_path / "clone", ["/scores/"])
    write = lambda path: path.write_text("u1,0.5\n")  # noqa: E731
    with pytest.raises(InputError, match="is inside a clone .* not ignored by git"):
        fileio.write_private(clone / "scores", write)
    fileio.write_private(clone / "scores" / "users.csv", write)
    assert (clone / "scores" / "users.csv").read_text() == "u1,0.5\n"
    (tmp_path / "other" / ".git").mkdir(parents=True)
    fileio.write_private(tmp_path / "other" / "users.csv", write)


def test_private_files_are_0600_also_in_folders_that_exist(tmp_path):
    previous = os.umask(0o022)
    try:
        (tmp_path / "shared").mkdir(mode=0o755)
        fileio.write_private(tmp_path / "shared" / "a.csv", lambda path: path.write_text("x"))
        fileio.write_private(tmp_path / "new" / "b.csv", lambda path: path.write_text("x"))
        with fileio.append_private([tmp_path / "shared" / "c.jsonl"]) as (file,):
            file.write("{}\n")
    finally:
        os.umask(previous)
    for path in (tmp_path / "shared" / "a.csv", tmp_path / "new" / "b.csv", tmp_path / "shared" / "c.jsonl"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path
    assert stat.S_IMODE((tmp_path / "new").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "shared").stat().st_mode) == 0o755  # a folder that existed keeps its mode


def test_private_write_errors_name_the_destination(tmp_path):
    """A library that names no file (PyArrow: PermissionError 13 without a filename) still gives an input error for the
    destination; a full disk stops (3), other system errors stay OSErrors (74)."""
    def failing(number):
        def write(path):
            raise OSError(number, os.strerror(number))
        return write

    target = tmp_path / "out" / "x.parquet"
    with pytest.raises(InputError, match=f"cannot write {target} .*Permission denied"):
        fileio.write_private(target, failing(errno.EACCES))
    with pytest.raises(RunStopped, match="free some space"):
        fileio.write_private(target, failing(errno.ENOSPC))
    with pytest.raises(OSError) as raised:
        fileio.write_private(target, failing(errno.EIO))
    assert raised.value.errno == errno.EIO and not isinstance(raised.value, InputError)
    assert os.listdir(tmp_path / "out") == []


def test_atomic_write_errors_name_the_destination(tmp_path):
    """A failed write of the temporary file, or its replace onto a folder, names the file asked for, with the same
    errno; an error of another file is kept as it is."""
    def denied(temporary):
        raise PermissionError(errno.EACCES, "Permission denied", str(temporary))

    (tmp_path / "folder").mkdir()
    for path, write, number in [(tmp_path / "a.json", denied, errno.EACCES),
                                (tmp_path / "folder", lambda temporary: temporary.write_text("x"), errno.EISDIR)]:
        with pytest.raises(OSError) as raised:
            fileio.write_atomic(path, write)
        assert (raised.value.errno, raised.value.filename) == (number, str(path))
    with pytest.raises(FileNotFoundError) as raised:
        fileio.write_atomic(tmp_path / "b.json", lambda temporary: open(tmp_path / "missing"))
    assert raised.value.filename == str(tmp_path / "missing")
    assert sorted(os.listdir(tmp_path)) == ["folder"]
