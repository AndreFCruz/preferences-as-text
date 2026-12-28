"""File helpers of the whole package: places for outputs with private text, atomic writes, claims, locks, JSON Lines.

JSON Lines files are append-only: a killed writer may leave a partial last line, which readers ignore and the file's
single writer cuts.
"""
from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import socket
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from textprefbench.errors import InputError, say, writing

if TYPE_CHECKING:
    import pyarrow as pa

BLOCK = 1 << 20  # bytes read at a time when hashing
SETTLED_S = 3.0  # a file modified longer ago than this has a timestamp that tells its versions apart
_digests: dict[tuple, str] = {}  # (function, content_key) -> digest of the files `digest_once` read in this process


def content_key(path: Path, stat: os.stat_result) -> tuple | None:
    """A cache key of what a file holds: (path, size, mtime, inode, ctime). None while the file was modified less
    than SETTLED_S ago: coarse timestamps (1 s on Lustre, 2 s on FAT) give a file rewritten meanwhile the same mtime."""
    if time.time() - stat.st_mtime < SETTLED_S:
        return None
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns


def digest_once(path: Path, digest: Callable[[Path], str]) -> str:
    """`digest(path)`, computed once per process while the file stays the same (`content_key`)."""
    path = Path(path).resolve()
    if (version := content_key(path, path.stat())) is None:
        return digest(path)
    key = digest.__name__, version
    if key not in _digests:
        _digests[key] = digest(path)
    return _digests[key]


def entries(folder: Path, pattern: str = "*") -> list[Path]:
    """The sorted paths in `folder` whose names match `pattern` (case-sensitive); none if there is no such folder.
    A folder that cannot be listed is an OSError, where Path.glob skips it."""
    try:
        names = os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(Path(folder) / name for name in names if fnmatch.fnmatchcase(name, pattern))


def failed_call(error: BaseException) -> bool:
    """Whether `error` is an OSError with an errno (EACCES, EIO): a failed read, which says nothing of the content.
    pyarrow and numpy raise bad content as other errors or as an OSError without errno."""
    return isinstance(error, OSError) and error.errno is not None


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


def _dumps(obj) -> str:
    return json.dumps(obj, indent=1) + "\n"


# --- outputs with private text --------------------------------------------------------------------------------


def _visible_to_git(path: Path, *, file: bool) -> Path | None:
    """The clone of the textprefbench repository that `path` is in, unless git ignores `path` there; else None. A
    folder pattern such as `/scores/` does not match a `file` of that name."""
    tree = next((folder for folder in (path, *path.parents) if (folder / ".git").exists()), None)
    if tree is None or not (tree / "textprefbench" / "pyproject.toml").is_file():
        return None
    try:
        found = subprocess.run(["git", "-C", str(tree), "check-ignore", "-q", f"{path}{'' if file else os.sep}"],
                               capture_output=True)
    except FileNotFoundError:  # no git, no commit
        return None
    return tree if found.returncode == 1 else None


def check_private(path: Path, flag: str = "--out", fix: str = "choose a folder outside it", *, file: bool = False,
                  git_ignored: bool = True) -> Path:
    """`path` resolved, checked as a place to write (a folder, or a `file`): InputError if something of another kind
    is there, if a file's folder cannot be written, or, with `git_ignored` (outputs with private text), if it is in a
    clone of the textprefbench repository that does not ignore it."""
    label = f"{flag} {path}" if flag else str(path)
    path = Path(path).resolve()
    if not file and path.exists() and not path.is_dir():
        raise InputError(f"{label} is a file: choose a folder")
    if file:
        if path.exists() and not path.is_file():
            raise InputError(f"{label} is {'a folder' if path.is_dir() else 'not a file'}: {fix}")
        folder = next(folder for folder in path.parents if folder.exists())
        if not folder.is_dir() or not os.access(folder, os.W_OK | os.X_OK):
            raise InputError(f"cannot write {label}: {folder} is not a folder this user can write: {fix}")
    if git_ignored and (tree := _visible_to_git(path, file=file)) is not None:
        raise InputError(f"{label} is inside a clone of the textprefbench repository ({tree}) and not ignored by git: "
                         f"{fix} or list it in .gitignore")
    return path


def make_private_dirs(path: Path) -> None:
    """Create `path` and its missing parents with mode 0700 (existing folders keep theirs)."""
    path = Path(path)
    if not path.exists():
        make_private_dirs(path.parent)
        path.mkdir(mode=0o700, exist_ok=True)


def create_private(path: Path) -> int:
    """A descriptor for writing of the new file `path`, mode 0600."""
    return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)


def write_private(path: Path, write: Callable[[Path], object]) -> None:
    """`write_atomic` of a file with private text, after `check_private`: new folders 0700, the file 0600; a failed
    write is `errors.unwritable`."""
    path = Path(path)
    check_private(path, "", "write it elsewhere", file=True)
    with writing(f"cannot write {path}", "choose a destination you can write"):
        make_private_dirs(path.parent)
        write_atomic(path, lambda temporary: (os.close(create_private(temporary)), write(temporary)))


@contextlib.contextmanager
def append_private(paths: Sequence[Path]) -> Iterator[list[TextIO]]:
    """The JSON Lines files `paths` with private text (`check_private`), open to append lines (line-buffered UTF-8)
    for their single writer: each made 0600 and cut after its last complete line."""
    for path in paths:
        check_private(path, "", "write it elsewhere", file=True)
    with contextlib.ExitStack() as stack:
        files = []
        for path in paths:
            descriptor = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
            files.append(stack.enter_context(open(descriptor, "a", buffering=1, encoding="utf-8")))
            os.fchmod(descriptor, 0o600)
            _cut_incomplete_line(descriptor)
        yield files


# --- atomic writes --------------------------------------------------------------------------------------------


def _temporary(path: Path) -> Path:
    """A unique name next to `path`: concurrent writers never share one."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """`write(temporary path)` in the same folder, then os.replace to `path`: readers never see a part. An OSError
    on the temporary file is raised naming `path`, the file the caller asked for."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    try:
        write(temporary)
        os.replace(temporary, path)
    except OSError as error:
        if error.errno is None or str(error.filename or temporary) != str(temporary):
            raise
        raise OSError(error.errno, error.strerror, str(path)) from None
    finally:
        temporary.unlink(missing_ok=True)


def write_json_private(path: Path, obj) -> None:
    """`write_json_atomic` with `write_private`."""
    write_private(path, lambda temporary: temporary.write_text(_dumps(obj), encoding="utf-8"))


def write_json_atomic(path: Path, obj) -> None:
    """Write `obj` as JSON (indent 1, trailing newline) with `write_atomic`."""
    write_atomic(path, lambda temporary: temporary.write_text(_dumps(obj), encoding="utf-8"))


def write_table_private(arrow: pa.Table, path: Path) -> None:
    """`datasets.write_parquet` with `write_private`."""
    from textprefbench import datasets

    write_private(path, lambda temporary: datasets.write_parquet(arrow, temporary))


def claim_json(path: Path, obj) -> bool:
    """Create the JSON file `path` unless it exists, by hard link of a complete temporary; True if this call did: of
    several processes exactly one wins, and none reads a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    try:
        temporary.write_text(_dumps(obj), encoding="utf-8")
        os.link(temporary, path)
        return True
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)


# --- locks ----------------------------------------------------------------------------------------------------


def pid_namespace() -> str | None:
    """The PID namespace of this process ("pid:[4026531836]"), or None without /proc."""
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def process_start(pid: int) -> int | None:
    """The start time of a process in clock ticks after boot (field 22 of /proc/<pid>/stat), or None."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return int(stat[stat.rindex(")") + 2:].split()[19])  # after the command name, which may hold spaces
    except (OSError, ValueError, IndexError):
        return None


def lock_owner() -> dict:
    """What a lock file names of its holder: host, pid, PID namespace, start time and a token."""
    return {"host": socket.gethostname(), "pid": os.getpid(), "pid_namespace": pid_namespace(),
            "process_start": process_start(os.getpid()), "token": uuid.uuid4().hex}


def holder_gone(holder: dict) -> bool:
    """Whether the `lock_owner` of a lock file no longer runs: a process of this host and PID namespace whose pid is
    unused or now another process's. Containers and batch jobs on one host share its name but not its PID namespace:
    a holder of another namespace is never gone."""
    pid = holder.get("pid")
    if (holder.get("host") != socket.gethostname() or type(pid) is not int or pid <= 0
            or holder.get("pid_namespace") != pid_namespace()):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # a process of another user
        pass
    return holder.get("process_start") not in (None, process_start(pid))


def claim_lock(path: Path, owner: dict) -> bool:
    """Create the lock file `path` unless it exists; True if this call did. Needs no hard links, unlike `claim_json`."""
    try:
        with open(path, "x", encoding="utf-8") as file:
            file.write(_dumps(owner))
    except FileExistsError:
        return False
    except OSError:  # a full disk: no empty lock stays behind
        Path(path).unlink(missing_ok=True)
        raise
    return True


@contextlib.contextmanager
def lock(path: Path, *, timeout: float, waiting: str | None = None) -> Iterator[None]:
    """Hold the JSON lock file `path`. While another process holds it, wait up to `timeout` seconds, then InputError;
    a gone holder's lock is taken over. `waiting`: the start of a line printed once while waiting."""
    path = Path(path)
    me, deadline = lock_owner(), time.monotonic() + timeout
    while not claim_lock(path, me):
        holder = read_holder(path)
        if holder is None:  # released meanwhile
            continue
        if holder_gone(holder) and take_over(path, holder, me):
            break
        held = (f"{path} is held by process {holder.get('pid')} on {holder.get('host')}: wait for it to finish, or "
                "delete the file if that process no longer runs")
        if time.monotonic() > deadline:
            raise InputError(held)
        if waiting is not None:
            say(f"{waiting}: {held}")
            waiting = None
        time.sleep(0.2)
    try:
        yield
    finally:
        if read_holder(path) == me:  # not deleted and taken by another process meanwhile
            path.unlink()


def take_over(path: Path, held: dict, mine: dict) -> bool:
    """Replace the JSON lock file `path`, read as `held` (a gone holder), by `mine`, unless another process did."""
    if read_holder(path) != held:
        return False
    write_json_atomic(path, mine)
    return True


def read_holder(path: Path) -> dict | None:
    """The holder of the JSON lock file `path`: None if there is none, {} (a live holder of no host) if it holds no
    JSON object."""
    try:
        holder = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError:
        return {}
    return holder if isinstance(holder, dict) else {}


# --- JSON and JSON Lines --------------------------------------------------------------------------------------


def read_json(path: Path, fix: str = "write to another folder", *, strict: bool = False) -> object | None:
    """The JSON value of `path`; None if it is missing or (unless `strict`: InputError, saying `fix`) not JSON."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as error:
        if strict:
            raise InputError(f"{path} is not valid JSON ({error}): restore it, or {fix}") from None
        return None


def package_versions(names) -> dict[str, str | None]:
    """name -> the installed version of each distribution in `names`, or None."""
    from importlib import metadata

    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def iter_jsonl(path: Path) -> Iterator[dict]:
    """The rows of a JSON Lines file, in constant memory, without an incomplete last line; none if it is missing."""
    try:
        file = open(path, "rb")
    except FileNotFoundError:
        return
    with file:
        for number, line in enumerate(file, 1):
            if not line.endswith(b"\n"):
                return  # being written, or cut off by a killed writer
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    raise InputError(f"{path}:{number} is not a JSON row: restore the file, or start again in "
                                     "another run folder") from None
                yield row


def _cut_incomplete_line(descriptor: int) -> None:
    """Cut the partial last line a killed writer left; for the file's single writer only."""
    end = position = os.fstat(descriptor).st_size
    while position > 0:  # search backwards, one block at a time: answer files can be large
        start = max(0, position - BLOCK)
        newline = os.pread(descriptor, position - start, start).rfind(b"\n")
        if newline >= 0:
            position = start + newline + 1
            break
        position = start
    if position != end:
        os.ftruncate(descriptor, position)
