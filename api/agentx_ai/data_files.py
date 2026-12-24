"""The files that hold what a user made or set: profiles, skills, teams, servers, settings.

A store reads its file at start, works in memory, and writes the whole file back on every
change. Two things could cost the user that file: a write that stops halfway, and a file
the store could not read in full (a typo in a hand edit, an entry of another version),
which the next write would replace with whatever the store has. Hence three rules:

- Every write goes through :func:`write_whole`, which writes all of a file or none of it.
- A store that cannot read its file, or a part of it, says so with :func:`mark_unreadable`
  and goes on. The first write after that keeps the file beside itself, as
  ``<name>.kept-<date>-<time>``, whatever has become of it by then.
- A store does not write at start while its file is marked (:func:`is_marked`). What it
  seeds or fills in then stays in memory, and the file stays as the user left it, to be
  repaired, until something is changed in the app.

Two things pass without a word, and are gone after the next write: a field that an entry
holds and its store does not know, and the first of a key that is there twice, since the
parser takes the last.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import stat
import uuid
from collections.abc import Callable, Collection, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

logger = logging.getLogger(__name__)

# The files this process could not read in full, and has not written since.
_marked: set[Path] = set()


def _target(path: Path) -> Path:
    """The file itself, where `path` is a link to it."""
    return Path(os.path.realpath(path))


def mark_unreadable(path: Path, why: object) -> None:
    """Say that a file, or a part of it, could not be read, so that the next write keeps it."""
    target = _target(path)
    _marked.add(target)
    logger.error(
        "%s could not be read in full: %s. The file is left as it is: repair it and restart. If "
        "something is saved before that, the file is first kept as %s.kept-<time>.", path, why, target.name,
    )


def is_marked(path: Path) -> bool:
    """Whether this process could not read the file in full, and has not written it since."""
    return _target(path) in _marked


# -- writing -----------------------------------------------------------------

# What the attempt to make a new file says in a folder that takes none.
_TAKES_NONE = (errno.EACCES, errno.EPERM, errno.EROFS)


def _create(path: Path, mode: int) -> int:
    """Open a new file, under a name that must be free, never more open to others than `mode`."""
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), mode)


def _fill(descriptor: int, data: bytes) -> None:
    """Write the data and see it on the disk."""
    with os.fdopen(descriptor, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _stand_for(path: Path, before: os.stat_result, mode: int) -> None:
    """Give a file the owner of the one it stands for, and the mode."""
    with contextlib.suppress(OSError, AttributeError):  # not ours to give away, or Windows
        os.chown(path, before.st_uid, before.st_gid)
    with contextlib.suppress(OSError):  # a file system without modes; the file is no more open than `mode`
        os.chmod(path, mode)


@contextlib.contextmanager
def _removed_on_failure(path: Path):
    try:
        yield
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise


def _keep_marked(target: Path, private: bool) -> None:
    """Keep a marked file beside itself: a copy, or the file itself when this user may not
    read it. Raises when it cannot be kept, so that it is not replaced either."""
    if target not in _marked:
        return
    try:
        before = target.stat()
        data = target.read_bytes() if os.access(target, os.R_OK) else None
    except FileNotFoundError:
        _marked.discard(target)  # it is gone: there is nothing to keep
        return
    name = f"{target.name}.kept-{datetime.now():%Y%m%d-%H%M%S}"
    kept, number = target.with_name(name), 1
    while True:
        try:
            descriptor = _create(kept, 0o600)
            break
        except FileExistsError:  # another process kept its own in the same second
            number += 1
            kept = target.with_name(f"{name}-{number}")
    if data is None:
        os.close(descriptor)
        try:
            os.replace(target, kept)
        except OSError as e:
            os.unlink(kept)  # the empty file that held the name
            if not isinstance(e, FileNotFoundError):
                raise
            _marked.discard(target)  # another process has just moved it
            return
    else:
        with _removed_on_failure(kept):
            _fill(descriptor, data)
            _stand_for(kept, before, 0o600 if private else stat.S_IMODE(before.st_mode))
    _marked.discard(target)
    logger.warning("Kept %s, which had not been read in full, as %s", target, kept.name)


def _write_in_place(target: Path, data: bytes, mode: int) -> None:
    """Write into a file that cannot be replaced; what it held goes back if that fails."""
    held = target.read_bytes()
    with contextlib.suppress(OSError):  # not our file
        os.chmod(target, mode)
    try:
        _fill(os.open(target, os.O_WRONLY | os.O_TRUNC | getattr(os, "O_BINARY", 0)), data)
    except BaseException:
        with contextlib.suppress(OSError):
            target.write_bytes(held)
        raise


def write_whole(path: Path, text: str, *, private: bool = False) -> None:
    """Write all of a file or, when anything goes wrong, none of it.

    The text goes into a temporary file beside the target, which then takes its place. The
    target keeps its permissions, and its owner when this process may give files away (the
    API container writes as root into the user's folder); a link still points where it did.
    A file that cannot be replaced (mounted into the container by itself, or in a folder
    that takes no new file) is written into. A write-protected one is left alone, unless
    this process is root, who may write everything. One that only another user may write is
    replaced where the folder allows it, and is this user's from then on. `private` is for
    a file with secrets: only its owner may read it.
    """
    target, data = _target(path), text.encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    before = target.stat() if target.exists() else None
    if before is not None and not before.st_mode & 0o200 and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, "the file is write-protected", str(target))
    mode = 0o600 if private else 0o666 if before is None else stat.S_IMODE(before.st_mode)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        descriptor = _create(tmp, mode)
    except OSError as e:
        if before is None or e.errno not in _TAKES_NONE:
            raise
        _keep_marked(target, private)
        _write_in_place(target, data, mode)
        return
    with _removed_on_failure(tmp):
        _fill(descriptor, data)
        if before is not None:
            _stand_for(tmp, before, mode)
        _keep_marked(target, private)
        try:
            os.replace(tmp, target)
        except OSError as e:
            if e.errno != errno.EBUSY:
                raise
            _write_in_place(target, data, mode)
            os.unlink(tmp)


# -- reading -----------------------------------------------------------------


def _reason(e: Exception) -> str:
    """Why something could not be read. This goes to the log, and the message of a parser or
    a validator can hold whole lines of the file, so those are told by their place. What is
    left names at most the one value that did not fit."""
    if isinstance(e, ValidationError):
        return ", ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in e.errors())
    if isinstance(e, yaml.YAMLError):
        place = getattr(e, "problem_mark", None)
        return type(e).__name__ + (f" in line {place.line + 1}, column {place.column + 1}" if place else "")
    return f"{type(e).__name__}: {e}"


_KINDS = {dict: "an object", list: "a list"}


def load_object(
    path: Path, holds: Mapping[str, type] | None = None, *, parse: Callable[[str], Any] = json.loads,
) -> dict[str, Any] | None:
    """Read a file that holds an object, or None when it holds none. That marks the file,
    unless it is not there or has nothing in it.

    `holds` names everything the store reads at the top of it, and of which kind. A key that
    is not among them (a mistyped one, say) marks the file, and so does a value of another
    kind, which is left out. Without `holds`, everything is returned as it is.
    """
    try:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return None
        found = parse(text)
        if not isinstance(found, dict):
            raise ValueError("it does not hold an object")
    except FileNotFoundError:
        return None
    except Exception as e:  # noqa: BLE001 — a store that cannot load still starts
        mark_unreadable(path, _reason(e))
        return None
    if holds is None:
        return found
    wrong = {key: kind for key, kind in holds.items() if not isinstance(found.get(key, kind()), kind)}
    unknown = [str(key) for key in found if key not in holds]
    if wrong or unknown:
        mark_unreadable(path, "; ".join([*(f"{key!r} is not {_KINDS[kind]}" for key, kind in wrong.items()),
                                         *(f"it holds {key!r}, which is not read" for key in unknown)]))
    return {key: value for key, value in found.items() if key in holds and key not in wrong}


def add_new(entries: dict[str, Any], key: str, entry: Any) -> None:
    """Add an entry to a store that is loading. A second one with the same id (a copy made by
    hand, say) is refused: the store would hold one of the two, and the next write drop the
    other."""
    if key in entries:
        raise ValueError(f"an entry before it has the id {key!r}")
    entries[key] = entry


def load_entries(
    path: Path, key: str, read: Callable[[Any], None], *, lists: Collection[str] = (),
) -> dict[str, Any] | None:
    """Read a YAML file that lists a store's entries under `key`, handing each to `read`.

    An entry that `read` cannot take is left out, and the others stay. The file may hold
    `lists` beside the entries. Returns the document; or None when the store has to fall
    back, because the file has no such list, or lists nothing but entries that cannot be read.
    """
    document = load_object(path, dict.fromkeys((key, *lists), list), parse=yaml.safe_load)
    if document is None:
        return None
    if key not in document:
        if document and not is_marked(path):  # commented out, say, with what the app wrote beside it left
            mark_unreadable(path, f"it holds no {key!r}")
        return None
    entries, failed = document[key], []
    for number, entry in enumerate(entries, 1):
        try:
            read(entry)
        except Exception as e:  # noqa: BLE001 — one bad entry must not take the others with it
            name = entry.get("name") or entry.get("id") if isinstance(entry, dict) else None
            failed.append(f"entry {number} of {len(entries)}, {str(name or 'unnamed')!r} ({_reason(e)})")
    if failed:
        mark_unreadable(path, "; ".join(failed))
    return None if failed and len(failed) == len(entries) else document
