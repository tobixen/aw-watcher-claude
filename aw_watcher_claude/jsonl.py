"""Byte-offset JSONL reading with torn-line salvage.

Transcripts are appended to live and are occasionally written by more than one
process at once, which produces two hazards this module exists to absorb:

* the trailing line may be half-written at the moment we read;
* a line may be *torn* -- a second complete JSON object spliced into the middle
  of a truncated one.

The first is handled structurally: we never commit an offset that is not
immediately after a newline, so a partial trailing line defers itself to the
next poll with no timers and no heuristics. The second is handled by salvage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator

#: Bound the salvage scan so a pathological megabyte-long line cannot stall the
#: daemon. Real torn lines are a few kilobytes.
_MAX_SALVAGE_BYTES = 1 << 20
_MAX_SALVAGE_OBJECTS = 8


@dataclass
class ReadStats:
    lines: int = 0
    torn: int = 0
    salvaged: int = 0
    unparseable: int = 0
    errors: list = field(default_factory=list)

    def merge(self, other: "ReadStats") -> None:
        self.lines += other.lines
        self.torn += other.torn
        self.salvaged += other.salvaged
        self.unparseable += other.unparseable
        self.errors.extend(other.errors)


def salvage(line: str) -> list:
    """Recover whole JSON objects embedded in a torn line.

    Scans for ``{"`` and tries :meth:`json.JSONDecoder.raw_decode` at each
    candidate, which pulls the intact object out of the wreckage. On the one
    real torn line in the corpus this recovers a complete assistant message
    containing a tool_use block that skipping the line would have lost.
    """
    if len(line) > _MAX_SALVAGE_BYTES:
        return []
    decoder = json.JSONDecoder()
    found: list = []
    index = 0
    attempts = 0
    while attempts < _MAX_SALVAGE_OBJECTS:
        start = line.find('{"', index)
        if start < 0:
            break
        attempts += 1
        try:
            obj, end = decoder.raw_decode(line, start)
        except ValueError:
            index = start + 1
            continue
        if isinstance(obj, dict) and "type" in obj:
            found.append(obj)
        index = end
        if end >= len(line):
            break
    return found


def read_new_lines(path: str, offset: int) -> tuple[list, int, ReadStats]:
    """Read complete lines from ``offset`` to EOF.

    Returns the parsed objects, the new offset to commit, and read statistics.
    The returned offset always points immediately after a newline, so it is
    safe to persist even if the writer is mid-line.
    """
    stats = ReadStats()
    with open(path, "rb") as handle:
        handle.seek(offset)
        buf = handle.read()

    last_newline = buf.rfind(b"\n")
    if last_newline < 0:
        return [], offset, stats  # nothing complete yet
    new_offset = offset + last_newline + 1

    objects: list = []
    position = offset
    for raw in buf[: last_newline + 1].split(b"\n")[:-1]:
        line_offset = position
        position += len(raw) + 1
        if not raw.strip():
            continue
        stats.lines += 1
        # Never 'strict': a concurrent writer can leave a partial UTF-8
        # sequence mid-line, and one bad byte must not cost the whole file.
        text = raw.decode("utf-8", errors="replace")
        try:
            obj = json.loads(text)
        except ValueError:
            recovered = salvage(text)
            if recovered:
                stats.torn += 1
                stats.salvaged += len(recovered)
                objects.extend(recovered)
            else:
                stats.unparseable += 1
                stats.errors.append((line_offset, text[:120]))
            continue
        if isinstance(obj, dict):
            objects.append(obj)
        else:
            stats.unparseable += 1

    return objects, new_offset, stats


def iter_file(path: str) -> Iterator[Any]:
    """Parse a whole file, for tests and one-shot inspection."""
    objects, _, _ = read_new_lines(path, 0)
    yield from objects
