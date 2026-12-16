"""Audit log tests. These never call the API."""

import json
from types import SimpleNamespace
from unittest import mock

import pytest

import agent


@pytest.fixture
def log(tmp_path, monkeypatch):
    statements = tmp_path / "statements"
    statements.mkdir()
    (statements / "jan.csv").write_text("date,amount\n", encoding="utf-8")
    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(agent, "STATEMENTS_DIR", statements.resolve())
    monkeypatch.setattr(agent, "AUDIT_LOG", path)
    return lambda: [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize(
    "name, tool_input, status, output",
    [
        ("read_statement", {"filename": "jan.csv"}, "ok", "date,amount\n"),
        ("read_statement", {"filename": "../x"}, "refused", "Refused: ../x is outside the statements folder"),
        ("read_statement", {"filename": "feb.csv"}, "error", "Error: no statement named feb.csv"),
        ("run_bash", {"command": "ls"}, "unknown_tool", "Unknown tool: run_bash"),
    ],
)
def test_logs_each_outcome(log, name, tool_input, status, output):
    assert agent.run_tool(name, tool_input) == output
    [record] = log()
    assert record["tool"] == name
    assert record["input"] == tool_input
    assert record["status"] == status
    assert record["output"] == output


def test_unexpected_exception_is_logged_and_reraised(log, monkeypatch):
    monkeypatch.setattr(agent, "list_statements", mock.Mock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        agent.run_tool("list_statements", {})
    [record] = log()
    assert record["status"] == "exception"
    assert record["output"] == "RuntimeError: boom"


def test_unwritable_log_does_not_break_the_tool(log, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(agent, "AUDIT_LOG", tmp_path)  # a directory
    assert agent.run_tool("list_statements", {}) == "jan.csv"
    assert "could not write audit log" in capsys.readouterr().err


def test_run_agent_logs_run_turn_and_tool_use_id(log):
    def call(tool_id):
        block = SimpleNamespace(type="tool_use", id=tool_id, name="list_statements", input={})
        return SimpleNamespace(stop_reason="tool_use", content=[block])

    done = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="ok")])
    with mock.patch.object(agent.anthropic, "Anthropic") as client:
        client.return_value.messages.create.side_effect = [call("a"), call("b"), done]
        assert agent.run_agent("hi") == "ok"
    first, second = log()
    assert (first["turn"], first["tool_use_id"]) == (1, "a")
    assert (second["turn"], second["tool_use_id"]) == (2, "b")
    assert first["run_id"] and first["run_id"] == second["run_id"]
