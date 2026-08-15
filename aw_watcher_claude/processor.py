"""Per-file driver: turns the parsed lines of one transcript into events."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

from .config import Settings
from .discovery import project_name
from .events import EmittedEvent
from .schema import Kind, classify, parse_ts
from .tools import ToolPairer
from .turns import OpenTurn, TurnBuilder

_KNOWN_SUBTYPES = frozenset(
    {
        "turn_duration",
        "compact_boundary",
        "away_summary",
        "informational",
        "local_command",
        "stop_hook_summary",
    }
)


class FileProcessor:
    """Owns the turn and tool state machines for a single transcript.

    Lines are consumed in file order, never sorted by timestamp: timestamps are
    not monotonic within a file (bookkeeping lines and concurrent writers
    interleave), but the ordering the state machines depend on -- a prompt
    precedes its work, a tool_use precedes its result -- holds in file order.
    """

    def __init__(
        self,
        settings: Settings,
        open_turn: Optional[dict] = None,
        pending_tools: Optional[dict] = None,
    ) -> None:
        self.settings = settings
        self.turns = TurnBuilder(settings, OpenTurn.from_dict(open_turn))
        self.tools = ToolPairer(settings, ToolPairer.load(pending_tools))
        self.last_timestamp: Optional[datetime] = None
        self.unknown_types: dict = {}

    def process(self, objects: list) -> list:
        events: list = []
        for obj in objects:
            events.extend(self._one(obj))
        return events

    def _one(self, obj: Any) -> list:
        kind = classify(obj)
        if kind is Kind.UNKNOWN:
            self._note_unknown(str(obj.get("type"))[:40])
        elif obj.get("type") == "system" and obj.get("subtype") not in _KNOWN_SUBTYPES:
            # Never ends a turn: an unrecognised subtype degrades segmentation
            # to the legacy path rather than silently truncating a duration.
            self._note_unknown(f"system:{str(obj.get('subtype'))[:32]}")

        ts = parse_ts(obj.get("timestamp"))
        if ts is not None and (self.last_timestamp is None or ts > self.last_timestamp):
            self.last_timestamp = ts

        events: list = []
        closing_key = self.turns.open_turn_key

        if kind is Kind.TOOL_RESULT:
            # Pair before feeding, so a result still lands on the turn that is
            # open at the time the line is read.
            events.extend(self.tools.note_results(obj))

        closed = self.turns.feed(obj, kind)

        if kind is Kind.ASSISTANT_BLOCK:
            turn = self.turns.open_turn
            names = self.tools.note_uses(
                obj,
                self._project(obj),
                turn.key if turn else None,
                turn.prompt_id if turn else None,
            )
            for name in names:
                self.turns.count_tool(name)

        if closed:
            # The turn just ended: anything it started and never finished is an
            # orphan, emitted ahead of the turn event so the timeline reads in
            # causal order.
            events.extend(self.tools.orphan(turn_key=closing_key))
            events.extend(closed)
        return events

    def _note_unknown(self, label: str) -> None:
        self.unknown_types[label] = self.unknown_types.get(label, 0) + 1

    def _project(self, obj: Any) -> str:
        if self.turns.open_turn is not None:
            return self.turns.open_turn.project
        return project_name(obj.get("cwd"))

    def sweep(self, now: datetime) -> list:
        """Orphan tool calls that have outlived --tool-timeout."""
        cutoff = now - timedelta(seconds=self.settings.tool_timeout)
        return self.tools.orphan(before=cutoff)

    def flush(self, now: datetime, force: bool = False) -> list:
        events: list = []
        closing_key = self.turns.open_turn_key
        closed = self.turns.flush(now, force=force)
        if closed:
            events.extend(self.tools.orphan(turn_key=closing_key))
            events.extend(closed)
        if force:
            events.extend(self.tools.orphan())
        return events

    # -- state -------------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "open_turn": self.turns.open_turn.to_dict() if self.turns.open_turn else None,
            "pending_tools": self.tools.to_dict(),
        }
