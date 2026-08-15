from datetime import timedelta

from aw_watcher_claude.processor import FileProcessor

from conftest import BASE, assistant, prompt, tool_result, tool_use, turn_end


def run(settings, lines, flush_after=10_000):
    proc = FileProcessor(settings)
    events = proc.process(lines)
    events.extend(proc.flush(BASE + timedelta(seconds=flush_after)))
    return proc, events


def tools(events):
    return [e for e in events if e.bucket == "tool"]


def test_duration_is_use_to_result(settings):
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_1", "Bash", {"command": "make test"})]),
        tool_result(46, "toolu_1"),
        turn_end(50, 49_000),
    ]
    _, events = run(settings, lines)
    (tool,) = tools(events)
    assert tool.duration == 45.0
    assert tool.data["tool_name"] == "Bash"
    assert tool.data["target"] == "make"
    assert tool.data["orphan"] is False
    # promptId never appears on assistant lines, so both join keys must be
    # inherited from the open turn or the tool bucket cannot be joined at all.
    assert tool.data["prompt_id"] == "p1"
    assert tool.data["turn_uuid"] == lines[0]["uuid"]


def test_parallel_calls_are_matched_by_id_not_order(settings):
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_a", "Read", {"file_path": "/home/dev/project/a.py"})]),
        assistant(1, [tool_use("toolu_b", "Read", {"file_path": "/home/dev/project/b.py"})]),
        tool_result(9, "toolu_b"),
        tool_result(4, "toolu_a"),
        turn_end(10, 9_000),
    ]
    _, events = run(settings, lines)
    by_id = {t.data["tool_use_id"]: t for t in tools(events)}
    assert by_id["toolu_a"].duration == 3.0
    assert by_id["toolu_b"].duration == 8.0


def test_agent_duration_comes_from_total_duration_ms(settings):
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_x", "Agent", {"subagent_type": "Explore"})]),
        tool_result(
            100,
            "toolu_x",
            result={
                "agentId": "ag-1",
                "agentType": "Explore",
                "status": "completed",
                "totalDurationMs": 90_500,
                "totalToolUseCount": 12,
                "totalTokens": 4321,
            },
        ),
        turn_end(101, 100_000),
    ]
    _, events = run(settings, lines)
    (tool,) = tools(events)
    assert tool.duration == 90.5  # authoritative, not the 99s wall gap
    assert tool.data["agent_type"] == "Explore"
    assert tool.data["agent_tool_count"] == 12
    assert tool.data["target"] == "Explore"


def test_orphan_emits_zero_duration_and_a_flag(settings):
    """A guessed duration would silently corrupt sum(duration)."""
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_lost", "Bash", {"command": "sleep 999"})]),
        turn_end(5, 4_000),
    ]
    _, events = run(settings, lines)
    (tool,) = tools(events)
    assert tool.duration == 0.0
    assert tool.data["orphan"] is True
    assert tool.data["is_error"] is None


def test_orphans_are_emitted_before_their_turn(settings):
    lines = [prompt(0), assistant(1, [tool_use("toolu_lost", "Bash", {"command": "x"})]), turn_end(5, 4_000)]
    _, events = run(settings, lines)
    assert [e.bucket for e in events] == ["tool", "turn"]


def test_long_tool_is_clamped(settings):
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_1", "Bash", {"command": "x"})]),
        tool_result(60 * 60 * 24 * 4, "toolu_1"),
        turn_end(60 * 60 * 24 * 4 + 1, 1_000),
    ]
    _, events = run(settings, lines)
    (tool,) = tools(events)
    assert tool.duration == settings.max_tool
    assert tool.data["duration_clamped"] is True


def test_error_results_are_marked(settings):
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_1", "Bash", {"command": "false"})]),
        tool_result(2, "toolu_1", is_error=True),
        turn_end(3, 2_000),
    ]
    _, events = run(settings, lines)
    assert tools(events)[0].data["is_error"] is True


def test_interrupted_result_counts_as_an_error(settings):
    lines = [
        prompt(0),
        assistant(1, [tool_use("toolu_1", "Bash", {"command": "x"})]),
        tool_result(2, "toolu_1", result={"stdout": "", "interrupted": True}),
        turn_end(3, 2_000),
    ]
    _, events = run(settings, lines)
    assert tools(events)[0].data["is_error"] is True


def test_tool_timeout_orphans_a_stuck_call(settings):
    proc = FileProcessor(settings)
    proc.process([prompt(0), assistant(1, [tool_use("toolu_stuck", "Bash", {"command": "x"})])])
    swept = proc.sweep(BASE + timedelta(seconds=settings.tool_timeout + 60))
    assert len(swept) == 1 and swept[0].data["orphan"] is True
