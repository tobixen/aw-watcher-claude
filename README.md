# aw-watcher-claude

An [ActivityWatch](https://activitywatch.net/) watcher for [Claude Code](https://claude.com/claude-code).

It records what you asked Claude to do, which tools it used, and how long each
task actually took — so you can look back and predict how long similar work
will take next time.

Rather than hooking into Claude Code, it reads the session transcripts Claude
Code already writes to `~/.claude/projects/`. That means **it can import your
existing history on first run** instead of starting from zero, it needs no
changes to your Claude Code configuration, and it adds no latency to your
sessions.

## Buckets

| Bucket | Type | One event per |
|---|---|---|
| `aw-watcher-claude_<host>` | `claude.turn` | user turn: timestamp = when you hit enter, duration = wall clock until Claude finished |
| `aw-watcher-claude-tools_<host>` | `claude.tool` | tool call: timestamp = dispatch, duration = until the result came back |

Tool events carry `turn_uuid` and `prompt_id`, which join them back to the turn
that issued them.

### Turn fields worth knowing

- `duration` is **wall clock**. `active_ms` is Claude Code's own *engaged* time,
  which excludes waiting on permission prompts and runs as low as 6% of wall
  clock; `blocked_ms` is the difference. Use whichever you mean.
- `trigger` is `human`, `command` (a `/compact`-style slash command),
  `task-notification` (a background task reporting back — real model work with
  zero human effort) or `peer` (a message from a subagent). **Filter on `trigger == "human"` for planning**; the
  others will skew any estimate.
- `outcome` is `completed`, `interrupted`, `api_error` or `stalled`.
- `confidence` is `exact` (closed by Claude Code's own turn-duration record),
  `inferred` (legacy session, or reconstructed) or `degraded` (clamped,
  abandoned, or missing a start). Ambiguous turns are always emitted and
  flagged, never dropped and never silently guessed.
- `duration_clamped` marks a turn capped at `--max-turn`; `raw_duration_s`
  keeps what it would have been.

## Install

```
emerge -av dev-python/aw-watcher-claude     # Gentoo, via the aw-overlay
```

Or from a checkout:

```
pip install --user .
```

## Use

Import everything Claude Code has already recorded, then check it before it
goes anywhere near your database:

```
aw-watcher-claude --backfill --dry-run | head
aw-watcher-claude --backfill
```

Then run it continuously:

```
aw-watcher-claude
```

`aw-qt` discovers any `aw-*` executable on `PATH`, so it appears in the tray
menu automatically. To start it with everything else, add it to
`~/.config/activitywatch/aw-qt/aw-qt.toml`:

```toml
[aw-qt]
autostart_modules = ["aw-server", "aw-watcher-afk", "aw-watcher-window", "aw-watcher-claude"]
```

## Privacy

The ActivityWatch database is unencrypted and browsable in aw-webui, so the
defaults are conservative:

- prompts are truncated to 200 characters (`--prompt-mode`: `full`, `truncate`,
  `hash`, `none`);
- tool targets are reduced to a file path, a bare program name for `Bash`, or a
  hostname for `WebFetch`. Full command lines, search patterns and URLs with
  query strings are **never** stored (`--redact-paths`: `basename`, `relative`,
  `full`).

Nothing leaves your machine: events go only to your own aw-server.

## Options

```
--backfill              Import existing transcripts once, then exit.
--since TEXT            Only emit events at/after this time (ISO8601, or 7d/24h/30m).
--dry-run               Print events as JSON; post nothing, commit nothing.
--prompt-mode MODE      full | truncate | hash | none          [truncate]
--prompt-chars N        Truncation length.                     [200]
--redact-paths MODE     basename | relative | full             [relative]
--host / --port         aw-server address.
--testing               Use the testing server (5666) and a separate state file.
--poll-interval SECS    How often to scan.                     [5.0]
--max-gap SECS          Silence after which a turn is abandoned. [1800]
--max-turn SECS         Ceiling on a turn's duration.          [21600]
--max-tool SECS         Ceiling on a tool call's duration.     [3600]
--reset-offsets         Re-read every transcript, keeping the dedup set.
--reset-all             Re-read everything and clear the dedup set.
-v / -vv                Info / debug logging.
```

## How it stays correct

Transcripts are an internal format that changes between Claude Code versions —
two generations already coexist *within single files* — and they are appended
live by more than one process. The parser is built for that:

- **Resume and fork replay earlier lines verbatim** into a new file with a new
  `sessionId` but the same `uuid`s. Deduplication keys on `uuid`, so resumed
  sessions are not double counted.
- **Exactly-once is client-side**: events are posted, *then* the read offset and
  emitted-id set are committed atomically, checkpointed after every file. A
  crash can only ever duplicate, never lose — and the duplicate is suppressed by
  the id set, which is re-seeded from the server if the state file is lost.
- **Offsets never advance past a partial line**, so a half-written trailing line
  defers itself to the next poll.
- **Torn lines are salvaged** rather than skipped: concurrent writers can splice
  one JSON object into the middle of another, and the intact one is recovered.
- **Unknown line types and fields degrade, never crash.** An unrecognised line
  still advances the turn's activity clock, so a future format addition cannot
  make a busy turn look abandoned.
- **If aw-server is down**, the offset is left uncommitted and the same lines are
  re-read when it returns. An outage costs latency and nothing else.

## Not collected

Subagent sidecar transcripts are not read: a subagent's duration is already
reported by the parent `Agent` tool call, and emitting both would nest events
and make `sum(duration)` meaningless. Note that parallel tool calls do overlap,
so the *tools* bucket is not additive; the *turns* bucket is.

## Development

```
python -m pytest
```

## License

MPL-2.0
