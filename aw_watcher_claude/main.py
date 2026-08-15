"""Command line entry point."""

from __future__ import annotations

import logging
import re
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import click

from . import __version__
from .config import Settings
from .discovery import DEFAULT_TRANSCRIPT_DIR
from .emitter import Emitter
from .runner import Runner
from .state import State, StateLocked, StateVersionError, state_path

logger = logging.getLogger("aw_watcher_claude")

_RELATIVE = re.compile(r"^(\d+)([dhm])$")
_UNITS = {"d": 86400, "h": 3600, "m": 60}


def parse_since(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    match = _RELATIVE.match(value.strip())
    if match:
        seconds = int(match.group(1)) * _UNITS[match.group(2)]
        return datetime.now(timezone.utc) - timedelta(seconds=seconds)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise click.BadParameter(f"not a timestamp or a 7d/24h/30m offset: {value}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__)
@click.option("--backfill", is_flag=True, help="Import existing transcripts once, then exit.")
@click.option("--since", default=None, help="Only emit events at/after this time (ISO8601, or 7d/24h/30m).")
@click.option("--host", default=None, help="aw-server host.")
@click.option("--port", default=None, type=int, help="aw-server port.")
@click.option("--testing", is_flag=True, help="Use the testing server (5666) and a separate state file.")
@click.option("--poll-interval", default=Settings.poll_interval, type=float, show_default=True)
@click.option("--transcript-dir", default=str(DEFAULT_TRANSCRIPT_DIR), show_default=True)
@click.option(
    "--prompt-mode",
    type=click.Choice(["full", "truncate", "hash", "none"]),
    default=Settings.prompt_mode,
    show_default=True,
    help="How much prompt text to store.",
)
@click.option("--prompt-chars", default=Settings.prompt_chars, type=int, show_default=True)
@click.option(
    "--redact-paths",
    type=click.Choice(["basename", "relative", "full"]),
    default=Settings.redact_paths,
    show_default=True,
)
@click.option("--max-gap", default=Settings.max_gap, type=float, show_default=True, help="Seconds of silence after which an open turn is abandoned.")
@click.option("--max-turn", default=Settings.max_turn, type=float, show_default=True, help="Ceiling on a turn's duration.")
@click.option("--max-tool", default=Settings.max_tool, type=float, show_default=True, help="Ceiling on a tool call's duration.")
@click.option("--tool-timeout", default=Settings.tool_timeout, type=float, show_default=True)
@click.option("--dedup-window", default=Settings.dedup_window_days, type=int, show_default=True, help="Days to retain emitted-event ids.")
@click.option("--reset-offsets", is_flag=True, help="Re-read every transcript from the start, keeping the dedup set.")
@click.option("--reset-all", is_flag=True, help="Re-read everything and clear the dedup set.")
@click.option("--dry-run", is_flag=True, help="Print events as JSON; post nothing and commit nothing.")
@click.option("-v", "--verbose", count=True, help="-v for info, -vv for debug.")
def main(**opts) -> None:
    """Track Claude Code turns, prompts and tool use in ActivityWatch."""
    logging.basicConfig(
        level=[logging.WARNING, logging.INFO, logging.DEBUG][min(opts["verbose"], 2)],
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    settings = Settings(
        transcript_dir=Path(opts["transcript_dir"]).expanduser(),
        max_gap=opts["max_gap"],
        max_turn=opts["max_turn"],
        max_tool=opts["max_tool"],
        tool_timeout=opts["tool_timeout"],
        prompt_mode=opts["prompt_mode"],
        prompt_chars=opts["prompt_chars"],
        redact_paths=opts["redact_paths"],
        poll_interval=opts["poll_interval"],
        dedup_window_days=opts["dedup_window"],
    )
    if settings.prompt_mode == "full":
        logger.warning(
            "--prompt-mode=full stores whole prompts in the ActivityWatch "
            "database, which is unencrypted and browsable in aw-webui"
        )

    since = parse_since(opts["since"])
    dry_run = opts["dry_run"]

    import socket

    state = State(state_path(opts["testing"]), socket.gethostname())
    try:
        state.acquire(blocking=True)
    except StateLocked as exc:
        raise SystemExit(f"aw-watcher-claude: {exc}")
    try:
        state.load()
    except StateVersionError as exc:
        raise SystemExit(f"aw-watcher-claude: {exc}")

    if opts["reset_all"]:
        state.reset_all()
    elif opts["reset_offsets"]:
        state.reset_offsets()

    emitter = Emitter(
        state,
        host=opts["host"],
        port=opts["port"],
        testing=opts["testing"],
        dry_run=dry_run,
    )
    try:
        emitter.connect()
    except Exception as exc:
        if not opts["backfill"]:
            logger.warning("could not reach aw-server yet (%s); will retry", exc)
        else:
            state.release()
            raise SystemExit(f"aw-watcher-claude: cannot reach aw-server: {exc}")

    runner = Runner(
        settings,
        state,
        emitter,
        since=since,
        on_commit=lambda: _commit(state, settings, dry_run),
    )

    stopping = {"flag": False}

    def _stop(signum, _frame):
        logger.info("signal %s received; finishing current pass", signum)
        stopping["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        if opts["backfill"]:
            stats = runner.scan()
            _commit(state, settings, dry_run)
            _report(stats, emitter, dry_run)
            raise SystemExit(1 if stats.offline else 0)

        logger.info("watching %s every %.1fs", settings.transcript_dir, settings.poll_interval)
        while not stopping["flag"]:
            stats = runner.scan()
            if emitter.client is None and not dry_run:
                try:
                    emitter.connect()
                except Exception as exc:
                    logger.debug("aw-server still unreachable: %s", exc)
            _commit(state, settings, dry_run)
            if stats.events:
                logger.info("emitted %d turn / %d tool events", stats.turns, stats.tools)
            _sleep(settings.poll_interval, stopping)
    finally:
        state.release()


def _commit(state: State, settings: Settings, dry_run: bool) -> None:
    if dry_run:
        return  # a dry run must never advance offsets
    state.prune(settings.dedup_window_days)
    if state.dirty:
        state.save()


def _sleep(seconds: float, stopping: dict) -> None:
    deadline = time.monotonic() + seconds
    while not stopping["flag"] and time.monotonic() < deadline:
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))


def _report(stats, emitter: Emitter, dry_run: bool) -> None:
    read = stats.read
    click.echo(
        f"scanned {stats.files} file(s), {read.lines} lines: "
        f"{stats.turns} turn + {stats.tools} tool events "
        f"({emitter.skipped} already present)",
        err=True,
    )
    if read.torn or read.unparseable:
        click.echo(
            f"lines: {read.torn} torn ({read.salvaged} object(s) salvaged), "
            f"{read.unparseable} unparseable",
            err=True,
        )
    if stats.unknown_types:
        click.echo(f"unrecognised line types: {stats.unknown_types}", err=True)
    if stats.orphaned_turn_ends:
        click.echo(
            f"WARNING: {stats.orphaned_turn_ends} turn_duration line(s) had no open turn "
            "-- turn segmentation may have drifted from the transcript format",
            err=True,
        )
    if dry_run:
        click.echo("dry run: nothing posted, no offsets committed", err=True)


if __name__ == "__main__":
    main()
