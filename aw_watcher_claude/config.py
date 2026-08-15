"""Runtime settings, all with defaults derived from measured transcript data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .discovery import DEFAULT_TRANSCRIPT_DIR


@dataclass
class Settings:
    transcript_dir: Path = DEFAULT_TRANSCRIPT_DIR

    #: Gap after which an open turn is considered abandoned. The p99 gap
    #: between consecutive lines inside a real turn is 303s and the p99 tool
    #: duration is 614s, so 1800s sits comfortably above both while still
    #: catching the pathological cases (one abandoned turn otherwise measures
    #: 187 hours).
    max_gap: float = 1800.0

    #: Hard ceiling on a turn's recorded duration. A single mis-measured event
    #: of tens of hours destroys every weekly aggregate it lands in, so the
    #: rare genuine outlier is clamped and flagged rather than trusted.
    max_turn: float = 6 * 3600.0

    #: Ceiling on a tool call. p99 legitimate is 614s; the corpus contains a
    #: 4.6-day Bash that is really a permission dialog outliving its session.
    max_tool: float = 3600.0

    #: A pending tool call with no result is orphaned after this long even if
    #: its turn is somehow still open.
    tool_timeout: float = 3600.0

    prompt_mode: str = "truncate"  # full | truncate | hash | none
    prompt_chars: int = 200
    redact_paths: str = "relative"  # basename | relative | full

    poll_interval: float = 5.0
    dedup_window_days: int = 30
