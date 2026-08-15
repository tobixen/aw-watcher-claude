"""Event records handed from the parsing layer to the emitter."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

TURN = "turn"
TOOL = "tool"

TURN_EVENT_TYPE = "claude.turn"
TOOL_EVENT_TYPE = "claude.tool"


@dataclass
class EmittedEvent:
    """One ActivityWatch event, before it reaches aw-client."""

    bucket: str  # TURN or TOOL
    key: str  # dedup key: prompt uuid, or tool_use id
    timestamp: datetime
    duration: float  # seconds, wall clock
    data: dict = field(default_factory=dict)

    def to_aw_event(self):
        from aw_core.models import Event

        return Event(
            timestamp=self.timestamp.astimezone(timezone.utc),
            duration=max(0.0, self.duration),
            data=self.data,
        )

    def to_json(self) -> dict:
        return {
            "bucket": self.bucket,
            "timestamp": self.timestamp.astimezone(timezone.utc).isoformat(),
            "duration": round(self.duration, 3),
            "data": self.data,
        }


def clamp(seconds: float, ceiling: float) -> tuple[float, bool]:
    """Clamp a duration, reporting whether it was capped."""
    if seconds < 0:
        return 0.0, True
    if seconds > ceiling:
        return ceiling, True
    return seconds, False


def iso(value: Any) -> Any:
    return value.astimezone(timezone.utc).isoformat() if isinstance(value, datetime) else value
