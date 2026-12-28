"""Synthetic transcript builders.

Fixtures are constructed rather than copied from real sessions: the structural
cases are what matter, and a repository of test data should not contain
anybody's prompts or shell history.
"""

from __future__ import annotations

import itertools
from datetime import datetime, timedelta, timezone

import pytest

from aw_watcher_claude.config import Settings

BASE = datetime(2026, 8, 1, 12, 0, 0, tzinfo=timezone.utc)
_counter = itertools.count(1)


def ts(offset_seconds: float) -> str:
    return (BASE + timedelta(seconds=offset_seconds)).isoformat().replace("+00:00", "Z")


def uid(prefix: str = "u") -> str:
    return f"{prefix}{next(_counter):04d}"


def envelope(at: float, **extra) -> dict:
    line = {
        "uuid": uid(),
        "parentUuid": None,
        "sessionId": "sess-1",
        "timestamp": ts(at),
        "cwd": "/home/dev/project",
        "gitBranch": "main",
        "version": "2.1.220",
        "userType": "external",
        "isSidechain": False,
    }
    line.update(extra)
    return line


def prompt(at: float, text: str = "do the thing", prompt_id: str = "p1", **extra) -> dict:
    return envelope(
        at,
        type="user",
        message={"role": "user", "content": text},
        origin={"kind": "human"},
        promptSource="typed",
        permissionMode="default",
        promptId=prompt_id,
        **extra,
    )


def notification(at: float, prompt_id: str = "p1") -> dict:
    text = (
        "<task-notification>\n<task-id>bg-7</task-id>\n"
        "<tool-use-id>toolu_bg7</tool-use-id>\n<status>completed</status>\n"
        "</task-notification>"
    )
    return envelope(
        at,
        type="user",
        message={"role": "user", "content": text},
        origin={"kind": "task-notification"},
        promptSource="system",
        promptId=prompt_id,
    )


def peer(at: float, prompt_id: str = "p1") -> dict:
    """A message from a subagent, as Claude Code 2.1.346 writes it: flagged isMeta."""
    return envelope(
        at,
        type="user",
        message={"role": "user", "content": "Finished: all tests pass."},
        isMeta=True,
        origin={"kind": "peer", "from": "agent-1", "senderTaskId": "agent-1"},
        promptSource="system",
        promptId=prompt_id,
    )


def interrupt(at: float, prompt_id: str = "p1") -> dict:
    return envelope(
        at,
        type="user",
        message={"role": "user", "content": "[Request interrupted by user for tool use]"},
        origin={"kind": "human"},
        promptId=prompt_id,
    )


def assistant(at: float, blocks: list, model="claude-opus-5", msg_id="msg_1", usage=None, **extra) -> dict:
    message = {
        "id": msg_id,
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": "tool_use",
    }
    if usage is not None:
        message["usage"] = usage
    return envelope(at, type="assistant", message=message, **extra)


def tool_use(tool_id: str, name: str, tool_input: dict) -> dict:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input,
            "caller": {"type": "direct"}}


def tool_result(at: float, tool_id: str, result=None, is_error=None, prompt_id="p1") -> dict:
    block = {"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}
    if is_error is not None:
        block["is_error"] = is_error
    return envelope(
        at,
        type="user",
        message={"role": "user", "content": [block]},
        toolUseResult=result if result is not None else {"stdout": "ok", "interrupted": False},
        promptId=prompt_id,
    )


def turn_end(at: float, duration_ms: int, prompt_id: str = "p1") -> dict:
    return envelope(
        at,
        type="system",
        subtype="turn_duration",
        durationMs=duration_ms,
        messageCount=4,
        promptId=prompt_id,
    )


def compact(at: float, duration_ms: int = 100_000) -> dict:
    return envelope(
        at,
        type="system",
        subtype="compact_boundary",
        compactMetadata={"durationMs": duration_ms, "trigger": "auto"},
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(transcript_dir=tmp_path)
