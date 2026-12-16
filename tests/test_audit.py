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


@pytest.mark.parametrize("path", ["data/audit.jsonl", "data/audit-evals.jsonl"])
def test_accepts_gitignored_log_paths(path):
    agent._check_audit_path((agent.ROOT / path).resolve())


def test_accepts_log_path_outside_the_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "STATEMENTS_DIR", tmp_path / "statements")
    agent._check_audit_path((tmp_path / "audit.jsonl").resolve())


@pytest.mark.parametrize(
    "path", ["audit.jsonl", "data/logs/audit.jsonl", "data/audit.log", "data/../audit.jsonl"]
)
def test_rejects_log_paths_git_would_pick_up(path):
    with pytest.raises(SystemExit, match="not gitignored"):
        agent._check_audit_path((agent.ROOT / path).resolve())


@pytest.mark.parametrize("inside_repo", [True, False])
def test_rejects_log_inside_statements_folder(tmp_path, monkeypatch, inside_repo):
    statements = agent.ROOT / "data" / "statements" if inside_repo else tmp_path.resolve()
    monkeypatch.setattr(agent, "STATEMENTS_DIR", statements)
    with pytest.raises(SystemExit, match="inside STATEMENTS_DIR"):
        agent._check_audit_path(statements / "audit.jsonl")


def test_existing_log_permissions_are_tightened(log):
    agent.AUDIT_LOG.touch()
    agent.AUDIT_LOG.chmod(0o644)
    agent.run_tool("list_statements", {})
    assert agent.AUDIT_LOG.stat().st_mode & 0o777 == 0o600


def test_nothing_is_written_if_permissions_cannot_be_tightened(log, monkeypatch, capsys):
    monkeypatch.setattr(agent.os, "fchmod", mock.Mock(side_effect=PermissionError("nope")))
    assert agent.run_tool("list_statements", {}) == "jan.csv"
    assert agent.AUDIT_LOG.read_text() == ""
    assert "could not write audit log" in capsys.readouterr().err


def test_unexpected_logging_error_does_not_break_the_tool(log, monkeypatch, capsys):
    monkeypatch.setattr(agent.json, "dumps", mock.Mock(side_effect=RecursionError("too deep")))
    assert agent.run_tool("list_statements", {}) == "jan.csv"
    assert "too deep" in capsys.readouterr().err


def test_run_agent_logs_given_run_id_and_case_id(log):
    block = SimpleNamespace(type="tool_use", id="a", name="list_statements", input={})
    responses = [
        SimpleNamespace(stop_reason="tool_use", content=[block]),
        SimpleNamespace(stop_reason="end_turn", content=[]),
    ]
    with mock.patch.object(agent.anthropic, "Anthropic") as client:
        client.return_value.messages.create.side_effect = responses
        agent.run_agent("hi", run_id="run-1", case_id="case-1")
    [record] = log()
    assert (record["run_id"], record["case_id"]) == ("run-1", "case-1")
