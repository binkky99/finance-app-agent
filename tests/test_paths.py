"""Path guard tests. These never call the API. Run with: python -m pytest tests/"""

import pytest

import agent


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    statements = tmp_path / "statements"
    statements.mkdir()
    (statements / "jan.csv").write_text("date,amount\n2026-01-01,-10\n", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("do not read", encoding="utf-8")
    monkeypatch.setattr(agent, "STATEMENTS_DIR", statements.resolve())
    monkeypatch.setattr(agent, "NOTES_FILE", (tmp_path / "notes.md").resolve())
    monkeypatch.setattr(agent, "AUDIT_LOG", tmp_path / "audit.jsonl")
    return tmp_path


def test_lists_statements(sandbox):
    assert agent.list_statements() == "jan.csv"


def test_reads_statement_inside_folder(sandbox):
    assert "2026-01-01" in agent.read_statement("jan.csv")


@pytest.mark.parametrize("filename", ["../secret.txt", "/etc/passwd", "../../etc/passwd"])
def test_rejects_paths_outside_statements_folder(sandbox, filename):
    result = agent.run_tool("read_statement", {"filename": filename})
    assert result.startswith("Refused") or result.startswith("Error")
    assert "do not read" not in result


def test_write_notes_writes_only_to_notes_file(sandbox):
    agent.run_tool("write_notes", {"content": "Biggest expense: rent"})
    assert "Biggest expense: rent" in (sandbox / "notes.md").read_text(encoding="utf-8")
    assert not (sandbox / "statements" / "notes.md").exists()


def test_write_notes_has_no_path_argument():
    # The only write tool takes content, never a path.
    write_tool = next(t for t in agent.TOOLS if t["name"] == "write_notes")
    assert list(write_tool["input_schema"]["properties"]) == ["content"]


def test_unknown_tool_is_reported_not_raised(sandbox):
    assert agent.run_tool("delete_everything", {}) == "Unknown tool: delete_everything"
