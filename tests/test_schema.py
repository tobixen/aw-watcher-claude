from aw_watcher_claude.schema import Kind, classify, redact_target

from conftest import assistant, compact, interrupt, notification, prompt, tool_result, turn_end


def test_human_prompt_is_a_prompt():
    assert classify(prompt(0)) is Kind.PROMPT


def test_meta_user_line_is_not_a_prompt():
    line = prompt(0)
    line["isMeta"] = True
    assert classify(line) is Kind.BOOKKEEPING


def test_tool_result_wins_over_prompt():
    assert classify(tool_result(1, "toolu_1")) is Kind.TOOL_RESULT


def test_interrupt_detected_before_origin():
    assert classify(interrupt(1)) is Kind.INTERRUPT


def test_task_notification_is_its_own_kind():
    assert classify(notification(1)) is Kind.NOTIFICATION


def test_unknown_origin_never_starts_a_turn():
    line = prompt(0)
    line["origin"] = {"kind": "hook"}
    assert classify(line) is Kind.BOOKKEEPING


def test_legacy_prompt_without_origin():
    line = prompt(0)
    del line["origin"]
    line["version"] = "1.0.103"
    assert classify(line) is Kind.PROMPT


def test_legacy_command_envelope_is_bookkeeping():
    line = prompt(0, text="<command-name>/compact</command-name>")
    del line["origin"]
    assert classify(line) is Kind.BOOKKEEPING


def test_synthetic_interrupt_ack_is_bookkeeping():
    line = assistant(5, [{"type": "text", "text": "No response requested."}], model="<synthetic>")
    assert classify(line) is Kind.BOOKKEEPING


def test_turn_end_and_compaction():
    assert classify(turn_end(9, 1000)) is Kind.TURN_END
    assert classify(compact(9)) is Kind.COMPACT


def test_unknown_system_subtype_is_not_a_turn_end():
    line = turn_end(9, 1000)
    line["subtype"] = "something_new"
    assert classify(line) is not Kind.TURN_END


def test_unknown_type_is_flagged_not_crashed():
    assert classify({"type": "brand-new-thing"}) is Kind.UNKNOWN
    assert classify(None) is Kind.UNKNOWN


class TestRedaction:
    cwd = "/home/dev/project"

    def test_bash_keeps_only_the_program(self):
        target = redact_target("Bash", {"command": "git commit -m 'secret message'"}, self.cwd)
        assert target == "git"

    def test_bash_skips_env_assignments(self):
        target = redact_target("Bash", {"command": "TOKEN=abc123 curl https://example.com"}, self.cwd)
        assert target == "curl"

    def test_bash_survives_unbalanced_quotes(self):
        assert redact_target("Bash", {"command": "echo 'unterminated"}, self.cwd) == "echo"

    def test_read_path_is_relative_to_cwd(self):
        target = redact_target("Read", {"file_path": "/home/dev/project/src/app.py"}, self.cwd)
        assert target == "src/app.py"

    def test_read_path_outside_cwd_stays_absolute(self):
        target = redact_target("Read", {"file_path": "/etc/passwd"}, self.cwd)
        assert target == "/etc/passwd"

    def test_basename_mode(self):
        target = redact_target("Read", {"file_path": "/home/dev/project/src/app.py"}, self.cwd, "basename")
        assert target == "app.py"

    def test_grep_never_returns_the_pattern(self):
        target = redact_target("Grep", {"pattern": "AKIA[0-9A-Z]{16}", "path": "/home/dev/project/src"}, self.cwd)
        assert target == "src"
        assert "AKIA" not in (target or "")

    def test_webfetch_keeps_host_only(self):
        target = redact_target("WebFetch", {"url": "https://example.com/secret/path?token=xyz"}, self.cwd)
        assert target == "example.com"

    def test_websearch_query_is_never_stored(self):
        assert redact_target("WebSearch", {"query": "how to do the thing"}, self.cwd) is None

    def test_mcp_tool_reduces_to_server(self):
        assert redact_target("mcp__github__search_repos", {"q": "x"}, self.cwd) == "github"

    def test_unknown_tool_returns_nothing(self):
        assert redact_target("SomeFutureTool", {"secret": "value"}, self.cwd) is None

    def test_non_dict_input_is_safe(self):
        assert redact_target("Bash", None, self.cwd) is None
