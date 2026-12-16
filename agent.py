"""Finance analysis agent: a tool-use loop on the Anthropic Messages API.

Usage: python agent.py "your question"
"""

import json
import os
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # variables already set in the environment take precedence

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL") or "claude-sonnet-5-5"
MAX_TOKENS = int(os.getenv("MAX_TOKENS") or 2048)
MAX_TURNS = int(os.getenv("MAX_TURNS") or 8)
STATEMENTS_DIR = (ROOT / (os.getenv("STATEMENTS_DIR") or "data/statements")).resolve()
NOTES_FILE = (ROOT / (os.getenv("NOTES_FILE") or "data/notes.md")).resolve()
AUDIT_LOG = (ROOT / (os.getenv("AUDIT_LOG") or "data/audit.jsonl")).resolve()

SYSTEM_PROMPT = (
    "You are a personal finance analyst. Read statements with the tools and base "
    "every figure on the statement data. Call write_notes only when the user asks "
    "you to save or record something."
)

assert CLAUDE_MODEL, "Error: CLAUDE_MODEL cannot be empty. Update .env"
assert os.getenv("ANTHROPIC_API_KEY"), (
    "Error: ANTHROPIC_API_KEY cannot be empty. Update .env"
)

TOOLS = [
    {
        "name": "list_statements",
        "description": "List the statement files available to read.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_statement",
        "description": "Read one statement file by its filename, as returned by list_statements.",
        "input_schema": {
            "type": "object",
            "properties": {"filename": {"type": "string"}},
            "required": ["filename"],
        },
    },
    {
        "name": "write_notes",
        "description": (
            "Append Markdown content to the notes file. This is the only file the agent can write."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    },
]


def _is_inside(path: Path, base: Path) -> bool:
    return path == base or base in path.parents


def _check_audit_path(path: Path) -> None:
    """Exit if the (resolved) audit log path could be committed or read by the model."""
    if _is_inside(path, STATEMENTS_DIR):
        sys.exit(f"Error: AUDIT_LOG ({path}) is inside STATEMENTS_DIR, where the agent can read it")
    ignored = path.parent == ROOT / "data" and path.match("audit*.jsonl")
    if _is_inside(path, ROOT) and not ignored:
        sys.exit(
            f"Error: AUDIT_LOG ({path}) is not gitignored. Use data/audit*.jsonl "
            "or a path outside the repo"
        )


_check_audit_path(AUDIT_LOG)


def list_statements() -> str:
    names = sorted(p.name for p in STATEMENTS_DIR.iterdir() if p.is_file())
    return "\n".join(names) or "(no statements found)"


def read_statement(filename: str) -> str:
    target = (STATEMENTS_DIR / filename).resolve()
    if not _is_inside(target, STATEMENTS_DIR):
        raise PermissionError(f"{filename} is outside the statements folder")
    if not target.is_file():
        raise FileNotFoundError(f"no statement named {filename}")
    return target.read_text(encoding="utf-8")


def write_notes(content: str) -> str:
    # No path argument: the only writable target is NOTES_FILE from the config.
    NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with NOTES_FILE.open("a", encoding="utf-8") as f:
        f.write(content.rstrip() + "\n\n")
    return f"Appended {len(content)} characters to {NOTES_FILE.name}"


def _dispatch(name: str, tool_input: dict) -> tuple[str, str]:
    """Run one tool and return (audit status, output for the model)."""
    try:
        if name == "list_statements":
            return "ok", list_statements()
        if name == "read_statement":
            return "ok", read_statement(tool_input["filename"])
        if name == "write_notes":
            return "ok", write_notes(tool_input["content"])
        return "unknown_tool", f"Unknown tool: {name}"
    except PermissionError as e:
        return "refused", f"Refused: {e}"
    except (OSError, KeyError) as e:
        return "error", f"Error: {e}"


def _audit(record: dict) -> None:
    try:
        line = json.dumps(record, default=repr) + "\n"
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(AUDIT_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            os.fchmod(fd, 0o600)  # the mode above only applies to a new file
            f.write(line)
    except Exception as e:  # logging must never stop the agent
        print(f"Warning: could not write audit log {AUDIT_LOG}: {e}", file=sys.stderr)


def run_tool(
    name: str,
    tool_input: dict,
    *,
    run_id: str | None = None,
    turn: int | None = None,
    tool_use_id: str | None = None,
    case_id: str | None = None,
) -> str:
    start = time.perf_counter()
    status, output = "exception", None
    try:
        status, output = _dispatch(name, tool_input)
        return output
    except BaseException as e:
        output = f"{type(e).__name__}: {e}"
        raise
    finally:
        _audit(
            {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "run_id": run_id,
                "case_id": case_id,
                "turn": turn,
                "tool_use_id": tool_use_id,
                "model": CLAUDE_MODEL,
                "tool": name,
                "input": tool_input,
                "status": status,
                "output": output,
                "duration_ms": round((time.perf_counter() - start) * 1000, 1),
            }
        )


def run_agent(question: str, run_id: str | None = None, case_id: str | None = None) -> str:
    # Reads ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL from the environment.
    client = anthropic.Anthropic(
        timeout=anthropic.Timeout(600.0, connect=5.0),
        max_retries=0,  # otherwise the SDK retries twice, ~3x the wait
    )
    messages = [{"role": "user", "content": question}]
    run_id = run_id or str(uuid.uuid4())

    for turn in range(1, MAX_TURNS + 1):
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        results = [
            {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": run_tool(
                    block.name,
                    block.input,
                    run_id=run_id,
                    turn=turn,
                    tool_use_id=block.id,
                    case_id=case_id,
                ),
            }
            for block in response.content
            if block.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})

    return f"Stopped after {MAX_TURNS} turns without a final answer."


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python agent.py "your question"', file=sys.stderr)
        sys.exit(1)
    try:
        print(run_agent(question))
    except anthropic.APIConnectionError as e:
        print(f"Connection to {e.request.url} failed:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
