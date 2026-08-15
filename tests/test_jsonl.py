import json

from aw_watcher_claude.jsonl import read_new_lines, salvage


def write(path, lines):
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_reads_all_complete_lines(tmp_path):
    path = tmp_path / "s.jsonl"
    write(path, [{"type": "a"}, {"type": "b"}])
    objects, offset, stats = read_new_lines(str(path), 0)
    assert [o["type"] for o in objects] == ["a", "b"]
    assert offset == path.stat().st_size
    assert stats.unparseable == 0


def test_partial_trailing_line_is_deferred(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps({"type": "a"}) + "\n" + '{"type": "b"')  # no newline yet
    objects, offset, _ = read_new_lines(str(path), 0)
    assert [o["type"] for o in objects] == ["a"]
    # The offset stops after the newline, so the half-written line is re-read.
    assert offset == len(json.dumps({"type": "a"})) + 1

    # Once the writer finishes the line, resuming picks it up exactly once.
    path.write_text(json.dumps({"type": "a"}) + "\n" + json.dumps({"type": "b"}) + "\n")
    objects, offset, _ = read_new_lines(str(path), offset)
    assert [o["type"] for o in objects] == ["b"]
    assert offset == path.stat().st_size


def test_no_complete_line_yet(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text('{"type": "a"')
    objects, offset, _ = read_new_lines(str(path), 0)
    assert objects == [] and offset == 0


def test_torn_line_is_salvaged(tmp_path):
    """A complete object spliced into a truncated one is recovered."""
    intact = json.dumps({"type": "assistant", "uuid": "x", "message": {"id": "m"}})
    torn = '{"type":"file-history-snapshot","messageId":"' + intact
    path = tmp_path / "s.jsonl"
    path.write_text(torn + "\n" + json.dumps({"type": "after"}) + "\n")

    objects, offset, stats = read_new_lines(str(path), 0)
    assert stats.torn == 1 and stats.salvaged == 1 and stats.unparseable == 0
    assert [o["type"] for o in objects] == ["assistant", "after"]
    assert offset == path.stat().st_size


def test_unsalvageable_line_costs_only_that_line(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text("not json at all\n" + json.dumps({"type": "after"}) + "\n")
    objects, _, stats = read_new_lines(str(path), 0)
    assert stats.unparseable == 1
    assert [o["type"] for o in objects] == ["after"]


def test_salvage_bounds_its_scan():
    assert salvage("{" * 100) == []
