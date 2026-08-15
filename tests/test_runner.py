"""End-to-end behaviour of a scan pass: resume, dedup, and offline safety."""

import json

from aw_watcher_claude.emitter import Emitter, Offline
from aw_watcher_claude.runner import Runner
from aw_watcher_claude.state import State

from conftest import assistant, prompt, tool_result, tool_use, turn_end


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def append(path, lines):
    with open(path, "a") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")


def session(prompt_id="p1", text="do it"):
    return [
        prompt(0, text=text, prompt_id=prompt_id),
        assistant(1, [tool_use(f"toolu_{prompt_id}", "Bash", {"command": "ls -la"})]),
        tool_result(3, f"toolu_{prompt_id}", prompt_id=prompt_id),
        turn_end(4, 3_500, prompt_id=prompt_id),
    ]


def build(tmp_path, settings):
    state = State(tmp_path / "state.json", "testhost")
    emitter = Emitter(state, dry_run=True)
    settings.transcript_dir = tmp_path / "projects"
    return state, emitter, Runner(settings, state, emitter)


def emitted(capsys):
    out = capsys.readouterr().out.strip()
    return [json.loads(line) for line in out.splitlines() if line]


def test_full_pass_emits_turn_and_tool(tmp_path, settings, capsys):
    write(tmp_path / "projects" / "-home-dev-project" / "s1.jsonl", session())
    _, _, runner = build(tmp_path, settings)
    runner.scan()
    events = emitted(capsys)
    assert sorted(e["bucket"] for e in events) == ["tool", "turn"]


def test_rescanning_the_same_file_emits_nothing_new(tmp_path, settings, capsys):
    write(tmp_path / "projects" / "-home-dev-project" / "s1.jsonl", session())
    _, _, runner = build(tmp_path, settings)
    runner.scan()
    capsys.readouterr()
    runner.scan()
    assert emitted(capsys) == []


def test_appended_lines_resume_from_the_committed_offset(tmp_path, settings, capsys):
    path = tmp_path / "projects" / "-home-dev-project" / "s1.jsonl"
    write(path, session())
    _, _, runner = build(tmp_path, settings)
    runner.scan()
    capsys.readouterr()

    append(path, session(prompt_id="p2"))
    runner.scan()
    events = emitted(capsys)
    assert len(events) == 2
    assert {e["data"]["prompt_id"] for e in events} == {"p2"}


def test_resumed_session_replay_is_not_double_counted(tmp_path, settings, capsys):
    """Resume rewrites sessionId but keeps every uuid, so dedup must key on uuid."""
    project = tmp_path / "projects" / "-home-dev-project"
    original = session()
    write(project / "s1.jsonl", original)

    replayed = [dict(line, sessionId="sess-2") for line in original]
    write(project / "s2.jsonl", replayed + session(prompt_id="p9"))

    _, _, runner = build(tmp_path, settings)
    runner.scan()
    events = emitted(capsys)
    # Two turns total: the original and the one genuinely new to s2.
    turns = [e for e in events if e["bucket"] == "turn"]
    assert len(turns) == 2
    assert len({e["data"]["uuid"] for e in turns}) == 2


def test_offline_leaves_the_offset_uncommitted(tmp_path, settings, capsys):
    write(tmp_path / "projects" / "-home-dev-project" / "s1.jsonl", session())
    state, emitter, runner = build(tmp_path, settings)

    def fail(_events):
        raise Offline("server down")

    emitter.emit = fail
    stats = runner.scan()
    assert stats.offline is True
    assert all(rec.get("offset", 0) == 0 for rec in state.files.values())

    # When the server returns, the same lines are re-read and emitted once.
    emitter.emit = Emitter.emit.__get__(emitter)
    runner.scan()
    assert len(emitted(capsys)) == 2


def test_a_dry_run_never_commits(tmp_path, settings, capsys):
    write(tmp_path / "projects" / "-home-dev-project" / "s1.jsonl", session())
    state, _, runner = build(tmp_path, settings)
    runner.scan()
    capsys.readouterr()
    assert not (tmp_path / "state.json").exists()
