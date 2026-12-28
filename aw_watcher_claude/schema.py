"""Tolerant readers for Claude Code transcript lines.

Every accessor in here assumes the schema may change under it. Two format
generations already coexist *within single files* (1.0.103 and 2.1.220 lines
interleaved), so nothing branches on ``version`` -- rules key off feature
presence instead. There are no subscript accesses on parsed JSON anywhere in
this module: a KeyError in a daemon that runs for weeks is a silent data gap.
"""

from __future__ import annotations

import os
import posixpath
import shlex
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from urllib.parse import urlsplit


class Kind(str, Enum):
    PROMPT = "prompt"
    NOTIFICATION = "notification"
    INTERRUPT = "interrupt"
    TOOL_RESULT = "tool_result"
    ASSISTANT_BLOCK = "assistant_block"
    TURN_END = "turn_end"
    COMPACT = "compact"
    ENQUEUE = "enqueue"
    BOOKKEEPING = "bookkeeping"
    UNKNOWN = "unknown"


#: Prefixes that mark a ``user`` line as machinery rather than something the
#: human typed. Only consulted on legacy lines that carry no ``origin`` field;
#: without it legacy files yield roughly twice the true prompt count.
_LEGACY_NON_PROMPT_PREFIXES = (
    "<command-name>",
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<local-command-caveat>",
    "<task-notification>",
    "<system-reminder>",
    "Caveat: The messages below",
)

_INTERRUPT_PREFIX = "[Request interrupted by user"


def get(obj: Any, *path: str, default: Any = None) -> Any:
    """Walk a chain of dict keys, returning ``default`` at the first miss."""
    cur = obj
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
        if cur is None:
            return default
    return cur


def parse_ts(value: Any) -> Optional[datetime]:
    """Parse a transcript ISO-8601 timestamp into an aware UTC datetime."""
    if not isinstance(value, str) or not value:
        return None
    try:
        # Python's fromisoformat handles the trailing "Z" only from 3.11 on;
        # normalising it keeps the parse cheap and version-independent.
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def message_text(obj: Any) -> str:
    """Concatenate the text of a message, whose content may be str or list."""
    content = get(obj, "message", "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "".join(p for p in parts if isinstance(p, str))
    return ""


def content_blocks(obj: Any) -> list:
    content = get(obj, "message", "content")
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def classify(obj: Any) -> Kind:
    """Map a parsed transcript line onto a :class:`Kind`.

    Ordering matters: the ``isMeta`` and ``toolUseResult`` tests must precede
    any inspection of the text, and the interrupt test must precede the
    ``origin`` test because interrupt lines also carry a human origin.
    """
    if not isinstance(obj, dict):
        return Kind.UNKNOWN
    line_type = obj.get("type")

    if line_type == "user":
        if get(obj, "origin", "kind") == "peer":
            # A message from a subagent. Flagged isMeta, yet it starts a turn.
            return Kind.NOTIFICATION
        if obj.get("isMeta") is True:
            return Kind.BOOKKEEPING
        if obj.get("toolUseResult") is not None:
            return Kind.TOOL_RESULT
        text = message_text(obj)
        if text.lstrip().startswith(_INTERRUPT_PREFIX):
            return Kind.INTERRUPT
        origin_kind = get(obj, "origin", "kind")
        if origin_kind == "human":
            return Kind.PROMPT
        if origin_kind == "task-notification":
            return Kind.NOTIFICATION
        if origin_kind is not None:
            # An unknown origin must never create a phantom human turn.
            return Kind.BOOKKEEPING
        stripped = text.lstrip()
        if not stripped.strip() or stripped.startswith(_LEGACY_NON_PROMPT_PREFIXES):
            return Kind.BOOKKEEPING
        return Kind.PROMPT

    if line_type == "assistant":
        if get(obj, "message", "model") == "<synthetic>":
            text = message_text(obj).lstrip()
            if text.startswith("No response requested."):
                # The acknowledgement of an interrupt. Its timestamp can be
                # days later than the interrupt itself, so it must not be
                # allowed to extend the turn.
                return Kind.BOOKKEEPING
        return Kind.ASSISTANT_BLOCK

    if line_type == "system":
        subtype = obj.get("subtype")
        if subtype == "turn_duration":
            return Kind.TURN_END
        if subtype == "compact_boundary":
            return Kind.COMPACT
        return Kind.BOOKKEEPING

    if line_type == "queue-operation":
        return Kind.ENQUEUE if obj.get("operation") == "enqueue" else Kind.BOOKKEEPING

    if line_type in (
        "attachment",
        "summary",
        "last-prompt",
        "permission-mode",
        "mode",
        "ai-title",
        "agent-name",
        "file-history-snapshot",
        "file-history-delta",
    ):
        return Kind.BOOKKEEPING

    return Kind.UNKNOWN


def is_api_error(obj: Any) -> Optional[str]:
    """Return the error text if this assistant line is a synthetic API error."""
    if get(obj, "message", "model") != "<synthetic>":
        return None
    text = message_text(obj).lstrip()
    return text[:200] if text.startswith("API Error") else None


# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------

_PATH_TOOLS = frozenset({"Read", "Edit", "Write", "MultiEdit", "NotebookEdit"})


def _render_path(path: Any, cwd: Optional[str], mode: str) -> Optional[str]:
    if not isinstance(path, str) or not path:
        return None
    if mode == "basename":
        return posixpath.basename(path) or path
    if mode == "relative" and cwd:
        try:
            if os.path.commonpath([path, cwd]) == cwd:
                return os.path.relpath(path, cwd)
        except ValueError:
            pass  # different drives / one path relative -- fall through
    return path


def redact_target(
    tool_name: str,
    tool_input: Any,
    cwd: Optional[str] = None,
    mode: str = "relative",
) -> Optional[str]:
    """Reduce a tool's input to a short, non-leaking descriptor.

    Deliberately narrow: this ends up in a database the user browses. Search
    patterns and full command lines are never returned, because both routinely
    contain content and secrets.
    """
    if not isinstance(tool_input, dict):
        return None

    if tool_name in _PATH_TOOLS:
        return _render_path(tool_input.get("file_path"), cwd, mode)

    if tool_name in ("Bash", "BashOutput"):
        command = tool_input.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        try:
            parts = shlex.split(command)
        except ValueError:
            # Unbalanced quotes are common; fall back to whitespace splitting.
            parts = command.split()
        for part in parts:
            if "=" in part.split("/")[0]:
                continue  # skip leading VAR=value assignments
            return posixpath.basename(part) or part
        return None

    if tool_name == "WebFetch":
        url = tool_input.get("url")
        if isinstance(url, str) and url:
            return urlsplit(url).netloc or None
        return None

    if tool_name in ("Glob", "Grep"):
        # Never the pattern -- patterns leak file content and identifiers.
        return _render_path(tool_input.get("path") or ".", cwd, mode)

    if tool_name in ("Agent", "Task"):
        subagent = tool_input.get("subagent_type")
        return subagent if isinstance(subagent, str) else None

    if tool_name.startswith("mcp__"):
        parts = tool_name.split("__")
        return parts[1] if len(parts) > 2 else None

    return None
