from datetime import timedelta

from aw_watcher_claude.processor import FileProcessor

from conftest import (
    BASE,
    assistant,
    compact,
    interrupt,
    notification,
    peer,
    prompt,
    tool_result,
    tool_use,
    turn_end,
)


def run(settings, lines, flush_after=None, force=False):
    proc = FileProcessor(settings)
    events = proc.process(lines)
    now = BASE + timedelta(seconds=flush_after if flush_after is not None else 10_000)
    events.extend(proc.flush(now, force=force))
    return proc, events


def turns(events):
    return [e for e in events if e.bucket == "turn"]


def test_simple_turn_closed_by_turn_duration(settings):
    _, events = run(settings, [prompt(0), assistant(5, [{"type": "text", "text": "hi"}]), turn_end(20, 15_000)])
    (turn,) = turns(events)
    assert turn.duration == 20.0  # wall clock, prompt to turn_duration
    assert turn.data["outcome"] == "completed"
    assert turn.data["confidence"] == "exact"
    # durationMs is engaged time; the gap becomes blocked time.
    assert turn.data["active_ms"] == 15_000
    assert turn.data["blocked_ms"] == 5_000


def test_interrupt_does_not_strand_the_turn_duration_line(settings):
    """Closing on interrupt would orphan the turn_duration that follows it."""
    proc, events = run(settings, [prompt(0), interrupt(10), turn_end(12, 9_000)])
    (turn,) = turns(events)
    assert proc.turns.orphaned_turn_ends == 0
    assert turn.data["outcome"] == "interrupted"
    assert turn.duration == 12.0


def test_abandoned_interrupt_ends_at_the_interrupt(settings):
    """Without this the turn would run to the next prompt, hours later."""
    _, events = run(settings, [prompt(0), interrupt(30), prompt(50_000, prompt_id="p2")])
    first = turns(events)[0]
    assert first.duration == 30.0
    assert first.data["outcome"] == "interrupted"


def test_stalled_turn_is_flagged_not_stretched(settings):
    _, events = run(settings, [prompt(0), assistant(5, [{"type": "text", "text": "x"}])], flush_after=9_000)
    (turn,) = turns(events)
    assert turn.duration == 5.0
    assert turn.data["outcome"] == "stalled"
    assert turn.data["confidence"] == "degraded"


def test_open_turn_is_not_emitted_until_it_finishes(settings):
    _, events = run(settings, [prompt(0), assistant(5, [{"type": "text", "text": "x"}])], flush_after=10)
    assert turns(events) == []


def test_long_turn_is_clamped_and_flagged(settings):
    _, events = run(settings, [prompt(0), turn_end(60 * 60 * 40, 1_000)])
    (turn,) = turns(events)
    assert turn.duration == settings.max_turn
    assert turn.data["duration_clamped"] is True
    assert turn.data["raw_duration_s"] == 144_000.0
    assert turn.data["confidence"] == "degraded"


def test_compaction_does_not_close_a_turn(settings):
    _, events = run(settings, [prompt(0), compact(10, 100_000), assistant(20, [{"type": "text", "text": "x"}]), turn_end(30, 25_000)])
    (turn,) = turns(events)
    assert turn.data["compactions"] == 1
    assert turn.data["compact_ms"] == 100_000
    assert turn.duration == 30.0


def test_task_notification_is_tagged_and_carries_no_prompt(settings):
    _, events = run(settings, [notification(0), turn_end(10, 9_000)])
    (turn,) = turns(events)
    assert turn.data["trigger"] == "task-notification"
    assert "prompt" not in turn.data
    assert turn.data["task_id"] == "bg-7"
    assert turn.data["status"] == "completed"


def test_human_turns_are_distinguishable_from_notifications(settings):
    _, events = run(settings, [prompt(0), turn_end(5, 4_000), notification(10, prompt_id="p2"), turn_end(15, 4_000)])
    assert [t.data["trigger"] for t in turns(events)] == ["human", "task-notification"]


def test_slash_command_is_tagged_not_counted_as_a_task(settings):
    _, events = run(settings, [prompt(0, text="/compact"), turn_end(3600, 1_000)])
    data = turns(events)[0].data
    assert data["trigger"] == "command"
    assert data["command"] == "compact"


def test_a_path_is_not_mistaken_for_a_slash_command(settings):
    _, events = run(settings, [prompt(0, text="/var/db/repos/aw-overlay needs a look"), turn_end(5, 1_000)])
    data = turns(events)[0].data
    assert data["trigger"] == "human"
    assert "command" not in data


class TestPromptModes:
    text = "x" * 500

    def test_truncate_is_the_default(self, settings):
        _, events = run(settings, [prompt(0, text=self.text), turn_end(5, 1_000)])
        data = turns(events)[0].data
        assert len(data["prompt"]) == 200
        assert data["prompt_truncated"] is True
        assert data["prompt_chars"] == 500

    def test_hash_mode_stores_no_text(self, settings):
        settings.prompt_mode = "hash"
        _, events = run(settings, [prompt(0, text=self.text), turn_end(5, 1_000)])
        data = turns(events)[0].data
        assert "prompt" not in data
        assert len(data["prompt_sha"]) == 16
        assert data["prompt_chars"] == 500

    def test_none_mode_stores_only_counts(self, settings):
        settings.prompt_mode = "none"
        _, events = run(settings, [prompt(0, text=self.text), turn_end(5, 1_000)])
        data = turns(events)[0].data
        assert "prompt" not in data and "prompt_sha" not in data
        assert data["prompt_words"] == 1

    def test_full_mode(self, settings):
        settings.prompt_mode = "full"
        _, events = run(settings, [prompt(0, text=self.text), turn_end(5, 1_000)])
        assert turns(events)[0].data["prompt"] == self.text


def test_tool_counts_come_from_uses_not_results(settings):
    """An interrupted turn should still report what it attempted."""
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_1", "Bash", {"command": "ls"})]),
        assistant(2, [tool_use("toolu_2", "Read", {"file_path": "/home/dev/project/a.py"})]),
        tool_result(3, "toolu_1"),
        interrupt(4),
        turn_end(5, 4_000),
    ]
    _, events = run(settings, lines)
    data = turns(events)[0].data
    assert data["tool_count"] == 2
    assert data["tool_counts"] == {"Bash": 1, "Read": 1}
    assert data["top_tool"] in ("Bash", "Read")


def test_usage_is_deduplicated_across_one_message_id(settings):
    """One API response spans several lines; naive summing inflates tokens."""
    usage_partial = {"input_tokens": 100, "output_tokens": 4, "cache_read_input_tokens": 10}
    usage_final = {"input_tokens": 100, "output_tokens": 104, "cache_read_input_tokens": 10}
    lines = [
        prompt(0),
        assistant(1, [{"type": "thinking", "thinking": "..."}], msg_id="msg_a", usage=usage_partial),
        assistant(2, [{"type": "text", "text": "done"}], msg_id="msg_a", usage=usage_final),
        turn_end(3, 2_000),
    ]
    _, events = run(settings, lines)
    data = turns(events)[0].data
    assert data["output_tokens"] == 104
    assert data["input_tokens"] == 100


def test_unknown_line_type_still_advances_the_clock(settings):
    """A future line type must not make a busy turn look stalled."""
    lines = [prompt(0), {"type": "brand-new", "timestamp": turn_end(1000, 0)["timestamp"]}]
    proc, events = run(settings, lines, flush_after=1_200)
    assert turns(events) == []  # still within max_gap of the unknown line
    assert proc.unknown_types == {"brand-new": 1}


def test_unknown_system_subtype_is_reported(settings):
    line = turn_end(10, 5_000)
    line["subtype"] = "future_thing"
    proc, events = run(settings, [prompt(0), line], flush_after=9_000)
    assert proc.unknown_types == {"system:future_thing": 1}
    assert turns(events)[0].data["outcome"] == "stalled"  # degraded, not wrong


def test_a_message_from_a_subagent_starts_a_turn(settings):
    """It is flagged isMeta, but Claude works on it, and a turn_duration follows."""
    proc, events = run(settings, [prompt(0), turn_end(10, 9_000), peer(60), assistant(65, []), turn_end(90, 25_000)])
    human, from_peer = turns(events)
    assert proc.turns.orphaned_turn_ends == 0
    assert human.duration == 10.0
    assert from_peer.duration == 30.0
    assert from_peer.data["active_ms"] == 25_000
    assert from_peer.data["trigger"] == "peer"
    assert "prompt" not in from_peer.data
