"""Locating Claude Code transcripts and identifying them across restarts."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

DEFAULT_TRANSCRIPT_DIR = Path.home() / ".claude" / "projects"

#: How much of the file head identifies it. Enough to cover the first line,
#: which contains a uuid and so is effectively unique per session.
_HEAD_BYTES = 4096


@dataclass(frozen=True)
class FileId:
    """Identity of a transcript file.

    ``(dev, ino)`` alone breaks when an inode is reused after a session file is
    deleted; the path alone breaks when ``~/.claude`` is restored or synced from
    another machine. Carrying a hash of the head disambiguates both directions.
    """

    dev: int
    ino: int
    head_sha: str

    @property
    def key(self) -> str:
        return f"{self.dev}:{self.ino}"


def identify(path: Path) -> Optional[FileId]:
    try:
        st = path.stat()
        with open(path, "rb") as handle:
            head = handle.read(_HEAD_BYTES)
    except OSError:
        return None
    return FileId(st.st_dev, st.st_ino, hashlib.sha256(head).hexdigest()[:32])


def find_transcripts(root: Path) -> Iterator[Path]:
    """Yield main session transcripts, newest-modified last.

    Subagent sidecars under ``<session>/subagents/`` are deliberately skipped:
    their durations are already reported by the parent Agent tool call, so
    emitting them too would nest events and break ``sum(duration)``.
    """
    if not root.is_dir():
        return
    found = []
    for project_dir in sorted(root.iterdir()):
        if not project_dir.is_dir():
            continue
        for entry in project_dir.glob("*.jsonl"):
            if entry.is_file():
                try:
                    found.append((entry.stat().st_mtime_ns, entry))
                except OSError:
                    continue
    for _, path in sorted(found, key=lambda pair: (pair[0], str(pair[1]))):
        yield path


def project_name(cwd: Optional[str], fallback_dir: Optional[str] = None) -> str:
    """Short label for a working directory.

    Derived from the in-file ``cwd``, never from the transcript directory name:
    that name is a lossy mangling (``/`` and ``.`` both become ``-``) that
    cannot be reversed.
    """
    if isinstance(cwd, str) and cwd.strip():
        return os.path.basename(cwd.rstrip("/")) or cwd
    if fallback_dir:
        return fallback_dir.lstrip("-")
    return "unknown"
