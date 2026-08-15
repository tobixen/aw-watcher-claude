"""Turn segmentation.

A *turn* is one user prompt and everything Claude did in response to it. On
format 2.1.220 the ``promptId`` field groups this exactly -- it is present on
100% of user lines and every tool result of a turn carries the promptId of the
prompt that started it -- so the modern path needs almost no heuristics. Legacy
1.0.103 sessions have no such field and fall back to a sequential state
machine, which is marked ``confidence: inferred``.

Three rules here are load-bearing and were each derived from a specific
failure observed in the corpus:

* an interrupt *flags* the turn but does not close it, because Claude Code
  emits ``turn_duration`` after an interrupt too. Closing on interrupt strands
  12 of those lines and leaves one abandoned turn measuring 187 hours;
* a ``task-notification`` prompt does start a turn, but is tagged so it can be
  filtered: it is real model work with zero human effort, and mixing it in
  poisons any prompt-length-to-duration correlation;
* compaction never closes a turn, and ``parentUuid`` chains are never used for
  grouping, because compaction severs them.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

from . import PARSER_VERSION
from .config import Settings
from .discovery import project_name
from .events import TURN, EmittedEvent, clamp, iso
from .schema import Kind, classify, get, is_api_error, message_text, parse_ts
from .usage import UsageAccumulator

_NOTIFICATION_TAGS = ("task-id", "tool-use-id", "status")

#: A typed slash command: "/compact", "/clear", "/review foo". Anchored so an
#: absolute path ("/var/db/repos/x") cannot match -- the first token must
#: contain no further separator.
_SLASH_COMMAND = re.compile(r"^/([a-zA-Z][\w-]*)(\s|$)")


@dataclass
class OpenTurn:
    key: str
    start: datetime
    last_activity: datetime
    prompt_id: Optional[str] = None
    session_id: Optional[str] = None
    cwd: Optional[str] = None
    project: str = "unknown"
    git_branch: Optional[str] = None
    permission_mode: Optional[str] = None
    effort: Optional[str] = None
    session_kind: Optional[str] = None
    model: Optional[str] = None
    trigger: str = "human"  # human | command | task-notification
    command: Optional[str] = None
    prompt_source: Optional[str] = None
    prompt: Optional[str] = None
    prompt_chars: int = 0
    prompt_words: int = 0
    prompt_sha: Optional[str] = None
    prompt_truncated: bool = False
    notification: dict = field(default_factory=dict)
    tool_counts: dict = field(default_factory=dict)
    tool_total: int = 0
    usage: UsageAccumulator = field(default_factory=UsageAccumulator)
    interrupted: bool = False
    interrupt_ts: Optional[datetime] = None
    api_error: Optional[str] = None
    compactions: int = 0
    compact_ms: int = 0
    active_ms: Optional[int] = None
    queued_wait_ms: Optional[int] = None
    start_inferred: bool = False

    def touch(self, ts: Optional[datetime]) -> None:
        if ts is not None and ts > self.last_activity:
            self.last_activity = ts

    def to_dict(self) -> dict:
        out = {
            key: iso(value)
            for key, value in self.__dict__.items()
            if key not in ("usage", "tool_counts", "notification")
        }
        out["usage"] = self.usage.to_dict()
        out["tool_counts"] = dict(self.tool_counts)
        out["notification"] = dict(self.notification)
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["OpenTurn"]:
        if not isinstance(raw, dict):
            return None
        start = parse_ts(raw.get("start"))
        if start is None:
            return None
        turn = cls(
            key=raw.get("key") or "",
            start=start,
            last_activity=parse_ts(raw.get("last_activity")) or start,
        )
        for name in list(turn.__dict__):
            if name in ("key", "start", "last_activity", "usage", "tool_counts", "notification"):
                continue
            if name in raw:
                setattr(turn, name, raw.get(name))
        turn.interrupt_ts = parse_ts(raw.get("interrupt_ts"))
        turn.usage = UsageAccumulator(raw.get("usage") if isinstance(raw.get("usage"), dict) else None)
        turn.tool_counts = dict(raw.get("tool_counts") or {})
        turn.notification = dict(raw.get("notification") or {})
        return turn


class TurnBuilder:
    """Consumes classified lines in file order and yields turn events."""

    def __init__(self, settings: Settings, open_turn: Optional[OpenTurn] = None) -> None:
        self.settings = settings
        self.open_turn: Optional[OpenTurn] = open_turn
        self.pending_enqueues: list = []
        self.saw_prompt_id = False
        #: turn_duration lines seen with no turn open. Zero across the whole
        #: corpus; a non-zero count is the signal that segmentation has drifted
        #: away from the transcript format.
        self.orphaned_turn_ends = 0

    # -- ingestion ---------------------------------------------------------

    def feed(self, obj: Any, kind: Kind) -> list:
        """Process one line; return any turn events it completed."""
        ts = parse_ts(obj.get("timestamp"))
        if obj.get("promptId"):
            self.saw_prompt_id = True

        if kind is Kind.ENQUEUE:
            self._record_enqueue(obj, ts)
            return []

        if kind in (Kind.PROMPT, Kind.NOTIFICATION):
            if ts is None:
                return []
            done = self._close_for_new_prompt(ts)
            self._open(obj, ts, kind)
            return done

        if self.open_turn is None:
            if kind is Kind.TURN_END:
                self.orphaned_turn_ends += 1
            return []

        if kind is Kind.TURN_END:
            duration_ms = obj.get("durationMs")
            if isinstance(duration_ms, int):
                self.open_turn.active_ms = duration_ms
            self.open_turn.touch(ts)
            return self._close("turn_duration", end=ts or self.open_turn.last_activity)

        if kind is Kind.INTERRUPT:
            # Flag only. The turn stays open so a following turn_duration line
            # is still consumed rather than orphaned.
            self.open_turn.interrupted = True
            if ts is not None and self.open_turn.interrupt_ts is None:
                self.open_turn.interrupt_ts = ts
            self.open_turn.touch(ts)
            return []

        if kind is Kind.COMPACT:
            self.open_turn.compactions += 1
            compact_ms = get(obj, "compactMetadata", "durationMs")
            if isinstance(compact_ms, int):
                self.open_turn.compact_ms += compact_ms
            self.open_turn.touch(ts)
            return []

        if kind is Kind.ASSISTANT_BLOCK:
            self._absorb_assistant(obj)

        # Any timestamped line inside an open turn advances the clock,
        # including UNKNOWN ones: a future line type that carried the bulk of
        # a long turn would otherwise make it look stalled and truncate it.
        self.open_turn.touch(ts)
        return []

    def _absorb_assistant(self, obj: Any) -> None:
        turn = self.open_turn
        assert turn is not None
        model = get(obj, "message", "model")
        if isinstance(model, str) and model != "<synthetic>":
            turn.model = model
        turn.usage.add(get(obj, "message", "id"), get(obj, "message", "usage"))
        error = is_api_error(obj)
        if error and not turn.api_error:
            turn.api_error = error

    def count_tool(self, name: str) -> None:
        """Record a tool call against the open turn.

        Counted on the *use*, not on the result, so an interrupted turn still
        reports what it attempted.
        """
        if self.open_turn is None or not isinstance(name, str):
            return
        self.open_turn.tool_counts[name] = self.open_turn.tool_counts.get(name, 0) + 1
        self.open_turn.tool_total += 1

    # -- opening and closing ----------------------------------------------

    def _record_enqueue(self, obj: Any, ts: Optional[datetime]) -> None:
        content = obj.get("content")
        if isinstance(content, str) and ts is not None:
            self.pending_enqueues.append((content.strip(), ts))
            del self.pending_enqueues[:-32]

    def _close_for_new_prompt(self, ts: datetime) -> list:
        if self.open_turn is None:
            return []
        gap = (ts - self.open_turn.last_activity).total_seconds()
        reason = "stalled" if gap > self.settings.max_gap else "superseded"
        return self._close(reason, end=self.open_turn.last_activity)

    def _open(self, obj: Any, ts: datetime, kind: Kind) -> None:
        text = message_text(obj)
        cwd = obj.get("cwd")
        turn = OpenTurn(
            key=obj.get("uuid") or _synthetic_key(obj, ts, text),
            start=ts,
            last_activity=ts,
            prompt_id=obj.get("promptId"),
            session_id=obj.get("sessionId"),
            cwd=cwd if isinstance(cwd, str) else None,
            project=project_name(cwd),
            git_branch=obj.get("gitBranch"),
            permission_mode=obj.get("permissionMode"),
            effort=obj.get("effort") if isinstance(obj.get("effort"), str) else None,
            session_kind=obj.get("sessionKind"),
            prompt_source=obj.get("promptSource"),
            trigger="task-notification" if kind is Kind.NOTIFICATION else "human",
        )

        if kind is Kind.NOTIFICATION:
            # The XML envelope is machinery, not a prompt. Keep its identifiers
            # so the turn can be joined back to the tool call that spawned it.
            turn.notification = _parse_notification(text)
        else:
            self._attach_prompt(turn, text)
            self._match_enqueue(turn, text, ts)
            command = _SLASH_COMMAND.match(text.strip())
            if command:
                # /compact, /clear and friends are session management, not
                # tasks. Tagging them keeps them out of any duration model
                # without discarding the record that they happened.
                turn.trigger = "command"
                turn.command = command.group(1)

        self.open_turn = turn

    def _attach_prompt(self, turn: OpenTurn, text: str) -> None:
        turn.prompt_chars = len(text)
        turn.prompt_words = len(text.split())
        mode = self.settings.prompt_mode
        if mode == "none":
            return
        if mode == "hash":
            turn.prompt_sha = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]
            return
        if mode == "full":
            turn.prompt = text
            return
        limit = self.settings.prompt_chars
        turn.prompt = text[:limit]
        turn.prompt_truncated = len(text) > limit

    def _match_enqueue(self, turn: OpenTurn, text: str, ts: datetime) -> None:
        """Attribute type-ahead wait time, only on an exact content match."""
        stripped = text.strip()
        for index, (content, enqueued_at) in enumerate(self.pending_enqueues):
            if content == stripped:
                turn.queued_wait_ms = int((ts - enqueued_at).total_seconds() * 1000)
                del self.pending_enqueues[index]
                return

    def _close(self, reason: str, end: Optional[datetime]) -> list:
        turn = self.open_turn
        self.open_turn = None
        if turn is None:
            return []

        if turn.interrupted and reason != "turn_duration" and turn.interrupt_ts is not None:
            end = turn.interrupt_ts
        if end is None:
            end = turn.last_activity

        raw_seconds = (end - turn.start).total_seconds()
        duration, clamped = clamp(raw_seconds, self.settings.max_turn)

        if turn.api_error:
            outcome = "api_error"
        elif turn.interrupted:
            outcome = "interrupted"
        elif reason in ("stalled", "superseded"):
            outcome = "stalled" if reason == "stalled" else "completed"
        elif reason == "open":
            outcome = "open"
        else:
            outcome = "completed"

        # Degradation is checked first: a clamped duration is not exact even
        # when the turn was closed by an authoritative turn_duration line.
        if clamped or turn.start_inferred or reason in ("stalled", "open"):
            confidence = "degraded"
        elif reason == "turn_duration" and turn.prompt_id:
            confidence = "exact"
        else:
            confidence = "inferred"

        return [EmittedEvent(TURN, turn.key, turn.start, duration, self._data(turn, duration, raw_seconds, outcome, confidence, clamped))]

    def _data(
        self,
        turn: OpenTurn,
        duration: float,
        raw_seconds: float,
        outcome: str,
        confidence: str,
        clamped: bool,
    ) -> dict:
        totals = turn.usage.totals()
        wall_ms = int(duration * 1000)
        data = {
            "uuid": turn.key,
            "session_id": turn.session_id,
            "prompt_id": turn.prompt_id,
            "project": turn.project,
            "cwd": turn.cwd,
            "git_branch": turn.git_branch,
            "model": turn.model,
            "permission_mode": turn.permission_mode,
            "effort": turn.effort,
            "session_kind": turn.session_kind,
            "trigger": turn.trigger,
            "prompt_source": turn.prompt_source,
            "prompt_chars": turn.prompt_chars,
            "prompt_words": turn.prompt_words,
            "tool_count": turn.tool_total,
            "tool_counts": dict(turn.tool_counts),
            "top_tool": _top_tool(turn.tool_counts),
            "input_tokens": totals["input_tokens"],
            "output_tokens": totals["output_tokens"],
            "cache_read_tokens": totals["cache_read_tokens"],
            "cache_creation_tokens": totals["cache_creation_tokens"],
            "compactions": turn.compactions,
            "interrupted": turn.interrupted,
            "outcome": outcome,
            "confidence": confidence,
            "parser_version": PARSER_VERSION,
        }
        if turn.prompt is not None:
            data["prompt"] = turn.prompt
            if turn.prompt_truncated:
                data["prompt_truncated"] = True
        if turn.prompt_sha:
            data["prompt_sha"] = turn.prompt_sha
        if turn.command:
            data["command"] = turn.command
        if turn.active_ms is not None:
            # durationMs is *engaged* time -- it excludes waiting on a
            # permission prompt, and runs as low as 0.06 of wall clock. The
            # event duration stays wall clock; this exposes the split.
            data["active_ms"] = turn.active_ms
            data["blocked_ms"] = max(0, wall_ms - turn.active_ms)
        if turn.compact_ms:
            data["compact_ms"] = turn.compact_ms
        if turn.queued_wait_ms is not None:
            data["queued_wait_ms"] = turn.queued_wait_ms
        if turn.api_error:
            data["api_error"] = turn.api_error
        if clamped:
            data["duration_clamped"] = True
            data["raw_duration_s"] = round(raw_seconds, 3)
        for key, value in turn.notification.items():
            data[key] = value
        return data

    # -- end of input ------------------------------------------------------

    def flush(self, now: datetime, force: bool) -> list:
        """Close the open turn if it is abandoned, or if ``force``.

        In backfill the caller passes the file's own last timestamp as ``now``:
        using wall-clock there would mark every turn in a three-week-old
        transcript as stalled.
        """
        if self.open_turn is None:
            return []
        idle = (now - self.open_turn.last_activity).total_seconds()
        if force:
            return self._close("open" if idle <= self.settings.max_gap else "stalled", end=None)
        if idle > self.settings.max_gap:
            return self._close("stalled", end=None)
        return []

    @property
    def open_turn_key(self) -> Optional[str]:
        return self.open_turn.key if self.open_turn else None


def _top_tool(counts: dict) -> Optional[str]:
    return max(counts, key=lambda name: counts[name]) if counts else None


def _synthetic_key(obj: Any, ts: datetime, text: str) -> str:
    seed = f"{obj.get('sessionId')}|{ts.isoformat()}|{text[:512]}"
    return "sha:" + hashlib.sha256(seed.encode("utf-8", "replace")).hexdigest()[:32]


def _parse_notification(text: str) -> dict:
    out = {}
    for tag in _NOTIFICATION_TAGS:
        match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
        if match:
            out[tag.replace("-", "_")] = match.group(1).strip()[:120]
    return out


def stale_after(settings: Settings) -> timedelta:
    return timedelta(seconds=settings.max_gap)
