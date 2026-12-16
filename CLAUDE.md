# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

- Setup: `uv venv .venv && VIRTUAL_ENV=.venv uv pip install -r requirements.txt` (plain `python -m venv` needs the `python3-venv` apt package here)
- Run: copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, then `.venv/bin/python agent.py "your question"`
- Tests (no API calls): `.venv/bin/python -m pytest tests/`
- Single test: `.venv/bin/python -m pytest tests/test_paths.py::test_write_notes_writes_only_to_notes_file`
- Evals (calls the agent's model and the judge; needs `JUDGE_API_KEY`): `.venv/bin/python evals/run.py`, optionally `--case <id>` or `--runs N`. Cases live in `evals/golden.json`; each names a folder of made-up statements in `evals/fixtures/`. Never put real statements there: their contents end up in requests to the judge.

## Architecture

Everything lives in `agent.py`: a tool-use loop on the Anthropic Messages API.

- `run_agent` sends the question, and while `stop_reason == "tool_use"` it executes each tool call with `run_tool` and returns the results. It stops after `MAX_TURNS`.
- Three tools are exposed: `list_statements`, `read_statement(filename)`, and `write_notes(content)`.
- Config comes from environment variables, loaded from `.env` at import time (existing env vars take precedence). `.env.example` lists them; all but the API key have defaults in `agent.py`.

## Audit log

`run_tool` appends one JSON line per tool call (input, output, status, run id) to `AUDIT_LOG` (default `data/audit.jsonl`; evals use `data/audit-evals.jsonl`). The logs contain full statement contents and are gitignored. `_check_audit_path` rejects an `AUDIT_LOG` inside `STATEMENTS_DIR`, or inside the repo and not matching `data/audit*.jsonl`.

## Write restriction

The only file the model can write to is `NOTES_FILE` (default `data/notes.md`), through the `write_notes` tool. The audit log is separate: `run_tool` writes it automatically on every tool call, and the model has no tool to write or edit it.

The restriction is enforced in code, not by the model:

- `write_notes` takes no path argument and always appends to `NOTES_FILE`.
- `read_statement` resolves the path and rejects anything outside `STATEMENTS_DIR`.

Keep it this way. Do not add a tool that accepts a path for writing. The path tests in `tests/test_paths.py` guard this.

## Notes

- `data/statements/sample.csv` is made-up sample data for testing.
- The API key is read from `ANTHROPIC_API_KEY` (environment or `.env`). `.env` is gitignored.
