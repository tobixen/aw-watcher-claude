"""Crash-safe watcher state: read offsets, open turns, and emitted-event ids.

The commit protocol is **post, then commit**. aw-client offers no
client-supplied event id and no queued non-heartbeat path, so exactly-once has
to be achieved on this side. Committing the offset first would mean a crash in
between loses events silently, which is the one failure mode that makes a
statistical dataset untrustworthy; posting first can only ever duplicate, which
is visible and repairable.

The duplicate window is then closed by the emitted-id set. That set is not
overhead invented for crash safety -- it is required anyway, because resuming
or forking a session replays earlier lines verbatim into a new file with the
same ``uuid``s, and without it every resumed turn would be counted twice.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

SCHEMA = 1

logger = logging.getLogger(__name__)


class StateLocked(Exception):
    """Another instance holds the state lock."""


class StateVersionError(Exception):
    """The state file was written by a newer watcher."""


def data_dir(testing: bool = False) -> Path:
    from aw_core.dirs import get_data_dir

    return Path(get_data_dir("aw-watcher-claude"))


class State:
    def __init__(self, path: Path, hostname: str) -> None:
        self.path = path
        self.hostname = hostname
        self.files: dict = {}
        self.emitted: dict = {"turn": {}, "tool": {}}
        self._lock_handle = None
        self.dirty = False

    # -- locking -----------------------------------------------------------

    def acquire(self, blocking: bool = True) -> None:
        """Take an exclusive lock for the process lifetime.

        A manual --backfill racing a running daemon on this file is the most
        likely real corruption path, so backfill blocks here rather than
        interleaving writes.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(".lock")
        handle = open(lock_path, "w")
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(handle.fileno(), flags)
        except OSError as exc:
            handle.close()
            raise StateLocked(f"another aw-watcher-claude holds {lock_path}") from exc
        self._lock_handle = handle

    def release(self) -> None:
        if self._lock_handle is not None:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
            self._lock_handle.close()
            self._lock_handle = None

    # -- persistence -------------------------------------------------------

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text())
        except FileNotFoundError:
            return
        except ValueError:
            logger.error("state file %s is unreadable; starting fresh", self.path)
            return
        schema = raw.get("schema")
        if isinstance(schema, int) and schema > SCHEMA:
            raise StateVersionError(
                f"{self.path} has schema {schema}, this build understands {SCHEMA}"
            )
        self.files = raw.get("files") if isinstance(raw.get("files"), dict) else {}
        emitted = raw.get("emitted") if isinstance(raw.get("emitted"), dict) else {}
        for bucket in ("turn", "tool"):
            entries = emitted.get(bucket)
            if isinstance(entries, list):
                self.emitted[bucket] = {
                    pair[0]: pair[1]
                    for pair in entries
                    if isinstance(pair, list) and len(pair) == 2
                }

    def save(self) -> None:
        payload = {
            "schema": SCHEMA,
            "hostname": self.hostname,
            "files": self.files,
            "emitted": {
                bucket: sorted(entries.items(), key=lambda pair: pair[1])
                for bucket, entries in self.emitted.items()
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as handle:
            json.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.path)
        # Without the directory fsync the rename itself can be lost on power
        # failure, leaving the old state alongside a vanished temp file.
        dir_fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        self.dirty = False

    # -- per-file records --------------------------------------------------

    def record(self, key: str) -> dict:
        rec = self.files.get(key)
        if not isinstance(rec, dict):
            rec = {"offset": 0, "open_turn": None, "pending_tools": {}}
            self.files[key] = rec
        return rec

    def adopt(self, key: str, head_sha: str, path: str, size: int) -> dict:
        """Fetch the record for a file, reconciling identity changes.

        Two cases must be told apart: an inode reused by a different file (the
        head hash differs -- discard), and the same file arriving under a new
        inode after ``~/.claude`` was restored or synced (the head hash matches
        an orphaned record -- adopt it).
        """
        rec = self.files.get(key)
        if isinstance(rec, dict):
            if rec.get("head_sha") in (None, head_sha):
                rec["head_sha"] = head_sha
                rec["path"] = path
                if size < rec.get("offset", 0):
                    logger.warning("%s shrank; re-reading from the start", path)
                    rec.update({"offset": 0, "open_turn": None, "pending_tools": {}})
                return rec
            logger.info("inode %s reused by %s; discarding stale offset", key, path)
            self.files.pop(key, None)

        for other_key, other in list(self.files.items()):
            if isinstance(other, dict) and other.get("head_sha") == head_sha:
                logger.info("adopting state for %s under new inode %s", path, key)
                self.files[key] = self.files.pop(other_key)
                self.files[key]["path"] = path
                return self.files[key]

        rec = self.record(key)
        rec["head_sha"] = head_sha
        rec["path"] = path
        return rec

    # -- dedup -------------------------------------------------------------

    def seen(self, bucket: str, key: str) -> bool:
        return key in self.emitted.get(bucket, {})

    def mark(self, bucket: str, key: str, when: Optional[float] = None) -> None:
        self.emitted.setdefault(bucket, {})[key] = when or time.time()

    def prune(self, window_days: int) -> int:
        cutoff = time.time() - window_days * 86400
        removed = 0
        for bucket, entries in self.emitted.items():
            for key, stamp in list(entries.items()):
                if not isinstance(stamp, (int, float)) or stamp < cutoff:
                    del entries[key]
                    removed += 1
        return removed

    def reset_offsets(self) -> None:
        for rec in self.files.values():
            if isinstance(rec, dict):
                rec.update({"offset": 0, "open_turn": None, "pending_tools": {}})

    def reset_all(self) -> None:
        self.files = {}
        self.emitted = {"turn": {}, "tool": {}}


def state_path(testing: bool = False) -> Path:
    name = "state-testing.json" if testing else "state.json"
    return data_dir(testing) / name
