"""One scan pass over the transcript tree, shared by backfill and the daemon.

Backfill and steady-state tailing are the same code path. The only differences
are that backfill runs the pass once and exits, and that it can filter output
with ``--since``. In particular both use wall-clock ``now`` to decide whether
an open turn has been abandoned, which gives the right answer in both cases:
the final turn of a three-week-old transcript really was abandoned, while the
final turn of the live transcript is genuinely still open and is carried in the
state file until it finishes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

from .config import Settings
from .discovery import find_transcripts, identify
from .emitter import Emitter, Offline
from .jsonl import ReadStats, read_new_lines
from .processor import FileProcessor
from .state import State

logger = logging.getLogger(__name__)


@dataclass
class ScanStats:
    files: int = 0
    events: int = 0
    turns: int = 0
    tools: int = 0
    read: ReadStats = field(default_factory=ReadStats)
    unknown_types: dict = field(default_factory=dict)
    #: turn_duration lines that arrived with no turn open. Should stay zero;
    #: a non-zero count means turn segmentation has drifted from the format.
    orphaned_turn_ends: int = 0
    offline: bool = False

    def note_unknown(self, unknown: dict) -> None:
        for name, count in unknown.items():
            self.unknown_types[name] = self.unknown_types.get(name, 0) + count


class Runner:
    def __init__(
        self,
        settings: Settings,
        state: State,
        emitter: Emitter,
        since: Optional[datetime] = None,
        on_commit: Optional[Callable[[], None]] = None,
    ) -> None:
        self.settings = settings
        self.state = state
        self.emitter = emitter
        self.since = since
        #: Called after each file is fully accounted for. Checkpointing per
        #: file rather than per pass bounds what a crash can duplicate to one
        #: file's events instead of a whole backfill's.
        self.on_commit = on_commit

    def scan(self) -> ScanStats:
        stats = ScanStats()
        now = datetime.now(timezone.utc)

        for path in find_transcripts(self.settings.transcript_dir):
            file_id = identify(path)
            if file_id is None:
                continue
            try:
                size = path.stat().st_size
                mtime = path.stat().st_mtime
            except OSError:
                continue
            # A file untouched since the cutoff holds no events after it.
            if self.since is not None and mtime < self.since.timestamp():
                continue

            record = self.state.adopt(file_id.key, file_id.head_sha, str(path), size)
            offset = record.get("offset", 0)
            if offset >= size and not record.get("open_turn") and not record.get("pending_tools"):
                continue

            try:
                objects, new_offset, read_stats = read_new_lines(str(path), offset)
            except OSError as exc:
                logger.warning("cannot read %s: %s", path, exc)
                continue

            stats.files += 1
            stats.read.merge(read_stats)
            if read_stats.unparseable and read_stats.lines:
                ratio = read_stats.unparseable / read_stats.lines
                if ratio > 0.05:
                    logger.error(
                        "%s: %.0f%% of lines unparseable; skipping this pass",
                        path,
                        ratio * 100,
                    )
                    continue

            processor = FileProcessor(
                self.settings, record.get("open_turn"), record.get("pending_tools")
            )
            events = processor.process(objects)
            events.extend(processor.sweep(now))
            events.extend(processor.flush(now))
            stats.note_unknown(processor.unknown_types)

            if self.since is not None:
                events = [e for e in events if e.timestamp >= self.since]

            try:
                posted = self.emitter.emit(events)
            except Offline as exc:
                # Leave the offset uncommitted: the same lines will be re-read
                # next pass, so an outage costs latency and nothing else.
                logger.warning("aw-server unreachable (%s); not committing offset", exc)
                stats.offline = True
                return stats

            for event in posted:
                stats.turns += event.bucket == "turn"
                stats.tools += event.bucket == "tool"
            stats.events += len(posted)
            stats.orphaned_turn_ends += processor.turns.orphaned_turn_ends

            snapshot = processor.snapshot()
            record["offset"] = new_offset
            record["open_turn"] = snapshot["open_turn"]
            record["pending_tools"] = snapshot["pending_tools"]
            self.state.dirty = True
            if self.on_commit is not None:
                self.on_commit()

        return stats
