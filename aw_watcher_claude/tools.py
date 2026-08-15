"""Pairing tool_use blocks with their tool_result lines.

Measured over 2,241 unique tool calls in the corpus: no result ever lands in a
different file from its use, none arrive out of order, the median line gap is
1 and the maximum 16, and 3 calls (0.13%) never get a result at all. A plain
dict from ``tool_use.id`` to a pending record is therefore sufficient -- no
matching window, no fuzzy correlation.

Two durations are honest here and one is not. The wall gap between use and
result is honest. ``toolUseResult.totalDurationMs`` on an Agent call is
honest -- it matched the wall gap to the millisecond on all 12 Agent calls, so
it is preferred where present. Guessing a duration for an orphan is not, so
orphans are emitted with duration 0 and flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from . import PARSER_VERSION
from .config import Settings
from .events import TOOL, EmittedEvent, clamp, iso
from .schema import content_blocks, get, parse_ts, redact_target

#: Per-file ceiling on unmatched calls, so one pathological file cannot grow
#: the state file without bound.
MAX_PENDING = 1024


@dataclass
class PendingTool:
    tool_use_id: str
    ts: datetime
    name: str
    target: Optional[str]
    session_id: Optional[str]
    prompt_id: Optional[str]
    project: str
    cwd: Optional[str]
    agent_type: Optional[str]
    caller: Optional[str]
    background: bool
    turn_key: Optional[str]

    def to_dict(self) -> dict:
        return {key: iso(value) for key, value in self.__dict__.items()}

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["PendingTool"]:
        if not isinstance(raw, dict):
            return None
        ts = parse_ts(raw.get("ts"))
        if ts is None or not raw.get("tool_use_id"):
            return None
        return cls(
            tool_use_id=raw.get("tool_use_id"),
            ts=ts,
            name=raw.get("name") or "unknown",
            target=raw.get("target"),
            session_id=raw.get("session_id"),
            prompt_id=raw.get("prompt_id"),
            project=raw.get("project") or "unknown",
            cwd=raw.get("cwd"),
            agent_type=raw.get("agent_type"),
            caller=raw.get("caller"),
            background=bool(raw.get("background")),
            turn_key=raw.get("turn_key"),
        )


class ToolPairer:
    def __init__(self, settings: Settings, pending: Optional[dict] = None) -> None:
        self.settings = settings
        self.pending: dict = dict(pending or {})
        self.evicted = 0

    # -- ingestion ---------------------------------------------------------

    def note_uses(
        self,
        obj: Any,
        project: str,
        turn_key: Optional[str],
        prompt_id: Optional[str] = None,
    ) -> list:
        """Register every tool_use block on an assistant line.

        ``prompt_id`` and ``turn_key`` come from the open turn, not from the
        line: ``promptId`` appears only on user lines, so reading it here would
        leave every tool event unjoinable to the turn that issued it.

        Returns the names of the registered calls so the caller can count them
        against the open turn.
        """
        names = []
        for block in content_blocks(obj):
            if block.get("type") != "tool_use":
                continue
            use_id = block.get("id")
            name = block.get("name")
            ts = parse_ts(obj.get("timestamp"))
            if not isinstance(use_id, str) or not isinstance(name, str) or ts is None:
                continue
            tool_input = block.get("input")
            cwd = obj.get("cwd")
            self.pending[use_id] = PendingTool(
                tool_use_id=use_id,
                ts=ts,
                name=name,
                target=redact_target(name, tool_input, cwd, self.settings.redact_paths),
                session_id=obj.get("sessionId"),
                prompt_id=prompt_id or obj.get("promptId"),
                project=project,
                cwd=cwd if isinstance(cwd, str) else None,
                agent_type=_input_str(tool_input, "subagent_type"),
                caller=get(block, "caller", "type"),
                background=bool(_input_value(tool_input, "run_in_background")),
                turn_key=turn_key,
            )
            names.append(name)
            self._evict_if_needed()
        return names

    def note_results(self, obj: Any) -> list:
        """Pair every tool_result block on a user line; yield tool events."""
        events = []
        result = obj.get("toolUseResult")
        result = result if isinstance(result, dict) else {}
        end_ts = parse_ts(obj.get("timestamp"))
        for block in content_blocks(obj):
            if block.get("type") != "tool_result":
                continue
            use_id = block.get("tool_use_id")
            pending = self.pending.pop(use_id, None) if isinstance(use_id, str) else None
            if pending is None or end_ts is None:
                continue
            events.append(self._emit(pending, block, result, end_ts))
        return events

    def _emit(self, pending: PendingTool, block: dict, result: dict, end_ts: datetime) -> EmittedEvent:
        seconds = (end_ts - pending.ts).total_seconds()
        total_ms = result.get("totalDurationMs")
        if pending.name in ("Agent", "Task") and isinstance(total_ms, (int, float)):
            seconds = float(total_ms) / 1000.0
        duration, clamped = clamp(seconds, self.settings.max_tool)

        data = self._base(pending)
        data["is_error"] = _is_error(block, result)
        data["orphan"] = False
        if clamped:
            data["duration_clamped"] = True
            data["raw_duration_s"] = round(seconds, 3)
        agent_type = result.get("agentType")
        if isinstance(agent_type, str):
            data["agent_type"] = agent_type
        for source, target in (("agentId", "agent_id"), ("totalToolUseCount", "agent_tool_count"), ("totalTokens", "agent_tokens")):
            value = result.get(source)
            if isinstance(value, (str, int)):
                data[target] = value
        task_id = result.get("backgroundTaskId")
        if isinstance(task_id, str):
            data["background_task_id"] = task_id
        return EmittedEvent(TOOL, pending.tool_use_id, pending.ts, duration, data)

    def _base(self, pending: PendingTool) -> dict:
        return {
            "tool_use_id": pending.tool_use_id,
            "tool_name": pending.name,
            "target": pending.target,
            "session_id": pending.session_id,
            "prompt_id": pending.prompt_id,
            # The uuid of the turn's prompt line: the join key back to the turn
            # bucket, and the only one that works on legacy sessions with no
            # promptId at all.
            "turn_uuid": pending.turn_key,
            "project": pending.project,
            "background": pending.background,
            "caller": pending.caller,
            "agent_type": pending.agent_type,
            "parser_version": PARSER_VERSION,
        }

    # -- orphans -----------------------------------------------------------

    def orphan(self, turn_key: Optional[str] = None, before: Optional[datetime] = None) -> list:
        """Emit zero-duration events for calls that never got a result.

        Zero is the only honest value: we know the call started and do not know
        when it ended, and any guess would silently corrupt sum(duration).
        """
        events = []
        for use_id, pending in list(self.pending.items()):
            if turn_key is not None and pending.turn_key != turn_key:
                continue
            if before is not None and pending.ts >= before:
                continue
            del self.pending[use_id]
            data = self._base(pending)
            data["is_error"] = None
            data["orphan"] = True
            events.append(EmittedEvent(TOOL, use_id, pending.ts, 0.0, data))
        return events

    def _evict_if_needed(self) -> None:
        while len(self.pending) > MAX_PENDING:
            oldest = next(iter(self.pending))
            del self.pending[oldest]
            self.evicted += 1

    def to_dict(self) -> dict:
        return {use_id: pending.to_dict() for use_id, pending in self.pending.items()}

    @staticmethod
    def load(raw: Any) -> dict:
        out = {}
        if isinstance(raw, dict):
            for use_id, value in raw.items():
                pending = PendingTool.from_dict(value)
                if pending is not None:
                    out[use_id] = pending
        return out


def _is_error(block: dict, result: dict) -> Optional[bool]:
    if isinstance(block.get("is_error"), bool):
        return block["is_error"]
    if result.get("interrupted") is True:
        return True
    status = result.get("status")
    if isinstance(status, str):
        return status not in ("completed", "success")
    return None


def _input_value(tool_input: Any, key: str) -> Any:
    return tool_input.get(key) if isinstance(tool_input, dict) else None


def _input_str(tool_input: Any, key: str) -> Optional[str]:
    value = _input_value(tool_input, key)
    return value if isinstance(value, str) else None
