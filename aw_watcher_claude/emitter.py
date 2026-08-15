"""Posting events to aw-server, with dedup and offline tolerance."""

from __future__ import annotations

import json
import logging
import socket
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional

from .events import TOOL, TOOL_EVENT_TYPE, TURN, TURN_EVENT_TYPE, EmittedEvent
from .state import State

logger = logging.getLogger(__name__)

CLIENT_NAME = "aw-watcher-claude"

#: How far back to read existing events at startup when seeding the dedup set.
RECONCILE_WINDOW = timedelta(hours=6)


class Offline(Exception):
    """aw-server is unreachable; the caller must not commit its offset."""


class Emitter:
    def __init__(
        self,
        state: State,
        host: Optional[str] = None,
        port: Optional[int] = None,
        testing: bool = False,
        dry_run: bool = False,
    ) -> None:
        self.state = state
        self.dry_run = dry_run
        self.hostname = socket.gethostname()
        self.buckets = {
            TURN: (f"{CLIENT_NAME}_{self.hostname}", TURN_EVENT_TYPE),
            TOOL: (f"{CLIENT_NAME}-tools_{self.hostname}", TOOL_EVENT_TYPE),
        }
        self.client = None
        self._host = host
        self._port = port
        self._testing = testing
        self.posted = 0
        self.skipped = 0

    def connect(self) -> None:
        if self.dry_run:
            return
        from aw_client import ActivityWatchClient

        self.client = ActivityWatchClient(
            CLIENT_NAME, testing=self._testing, host=self._host, port=self._port
        )
        for bucket_id, event_type in self.buckets.values():
            self.client.create_bucket(bucket_id, event_type)
        self._reconcile()

    def _reconcile(self) -> None:
        """Seed the dedup set from events already on the server.

        This closes the millisecond-wide window in which a crash between the
        HTTP 200 and the state write would duplicate a batch, and doubles as
        self-healing if the state file is lost.

        The window is chosen by *event* timestamp, not wall clock, so a recent
        window is useless after a crash during backfill: those events are dated
        weeks ago. When the state carries no ids at all -- a first run, or a
        lost or truncated state file -- the whole bucket is read instead.
        """
        recovering = not any(self.state.emitted.get(b) for b in self.buckets)
        start = None if recovering else datetime.now(timezone.utc) - RECONCILE_WINDOW
        if recovering:
            logger.info("no known event ids; reconciling against the full bucket history")
        for bucket, (bucket_id, _) in self.buckets.items():
            id_field = "uuid" if bucket == TURN else "tool_use_id"
            try:
                existing = self.client.get_events(bucket_id, start=start)
            except Exception as exc:  # server may be empty, new, or down
                logger.debug("reconcile skipped for %s: %s", bucket_id, exc)
                continue
            seeded = 0
            for event in existing:
                key = (event.data or {}).get(id_field)
                if isinstance(key, str) and not self.state.seen(bucket, key):
                    self.state.mark(bucket, key, event.timestamp.timestamp())
                    seeded += 1
            if seeded:
                logger.info("reconciled %d existing events from %s", seeded, bucket_id)

    def emit(self, events: list) -> list:
        """Post events, skipping ones already emitted; return those posted.

        On a connection failure this raises :class:`Offline` *before* marking
        anything, so the caller leaves its offset uncommitted and simply
        re-reads the same lines next poll.
        """
        fresh = [e for e in events if not self.state.seen(e.bucket, e.key)]
        self.skipped += len(events) - len(fresh)
        if not fresh:
            return []

        if self.dry_run:
            for event in fresh:
                sys.stdout.write(json.dumps(event.to_json(), default=str) + "\n")
                # Marked in memory only -- never saved -- so that a dry run
                # exercises the same dedup path as a real one and its counts
                # match what would actually be posted.
                self.state.mark(event.bucket, event.key, event.timestamp.timestamp())
            return fresh

        by_bucket: dict = {}
        for event in fresh:
            by_bucket.setdefault(event.bucket, []).append(event)

        for bucket, batch in by_bucket.items():
            bucket_id = self.buckets[bucket][0]
            batch.sort(key=lambda e: e.timestamp)
            for chunk in _chunks(batch, 500):
                try:
                    self.client.insert_events(bucket_id, [e.to_aw_event() for e in chunk])
                except Exception as exc:
                    raise Offline(f"could not post to {bucket_id}: {exc}") from exc
                for event in chunk:
                    self.state.mark(bucket, event.key, event.timestamp.timestamp())
                    self.posted += 1
        self.state.dirty = True
        return fresh


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]
