import json
import time

import pytest

from aw_watcher_claude.state import SCHEMA, State, StateLocked, StateVersionError


def make(tmp_path, name="state.json"):
    state = State(tmp_path / name, "testhost")
    return state


def test_roundtrip(tmp_path):
    state = make(tmp_path)
    state.record("1:2")["offset"] = 4096
    state.mark("turn", "uuid-a")
    state.save()

    reloaded = make(tmp_path)
    reloaded.load()
    assert reloaded.files["1:2"]["offset"] == 4096
    assert reloaded.seen("turn", "uuid-a")
    assert not reloaded.seen("tool", "uuid-a")


def test_save_is_atomic(tmp_path):
    state = make(tmp_path)
    state.mark("tool", "toolu_1")
    state.save()
    assert json.loads((tmp_path / "state.json").read_text())["schema"] == SCHEMA
    assert not list(tmp_path.glob("*.tmp"))


def test_corrupt_state_starts_fresh_rather_than_crashing(tmp_path):
    (tmp_path / "state.json").write_text("{not json")
    state = make(tmp_path)
    state.load()
    assert state.files == {}


def test_newer_schema_refuses_to_run(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"schema": SCHEMA + 1}))
    state = make(tmp_path)
    with pytest.raises(StateVersionError):
        state.load()


def test_lock_is_exclusive(tmp_path):
    first = make(tmp_path)
    first.acquire()
    second = make(tmp_path)
    with pytest.raises(StateLocked):
        second.acquire(blocking=False)
    first.release()
    second.acquire(blocking=False)
    second.release()


def test_prune_drops_only_old_ids(tmp_path):
    state = make(tmp_path)
    state.mark("turn", "fresh", time.time())
    state.mark("turn", "ancient", time.time() - 40 * 86400)
    assert state.prune(30) == 1
    assert state.seen("turn", "fresh")
    assert not state.seen("turn", "ancient")


class TestIdentity:
    def test_inode_reuse_discards_the_stale_offset(self, tmp_path):
        state = make(tmp_path)
        state.adopt("1:2", "head-a", "/a.jsonl", 100)["offset"] = 100
        record = state.adopt("1:2", "head-b", "/b.jsonl", 50)
        assert record["offset"] == 0

    def test_same_file_under_a_new_inode_is_adopted(self, tmp_path):
        """~/.claude restored from backup: new inode, same content."""
        state = make(tmp_path)
        state.adopt("1:2", "head-a", "/a.jsonl", 100)["offset"] = 100
        record = state.adopt("9:9", "head-a", "/a.jsonl", 100)
        assert record["offset"] == 100
        assert "1:2" not in state.files

    def test_truncation_restarts_the_file(self, tmp_path):
        state = make(tmp_path)
        state.adopt("1:2", "head-a", "/a.jsonl", 100)["offset"] = 100
        record = state.adopt("1:2", "head-a", "/a.jsonl", 10)
        assert record["offset"] == 0

    def test_reset_offsets_keeps_the_dedup_set(self, tmp_path):
        state = make(tmp_path)
        state.adopt("1:2", "head-a", "/a.jsonl", 100)["offset"] = 100
        state.mark("turn", "uuid-a")
        state.reset_offsets()
        assert state.files["1:2"]["offset"] == 0
        assert state.seen("turn", "uuid-a")

    def test_reset_all_clears_everything(self, tmp_path):
        state = make(tmp_path)
        state.adopt("1:2", "head-a", "/a.jsonl", 100)["offset"] = 100
        state.mark("turn", "uuid-a")
        state.reset_all()
        assert state.files == {}
        assert not state.seen("turn", "uuid-a")
