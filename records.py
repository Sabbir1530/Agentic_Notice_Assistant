"""Run-record schema, JSONL writer/reader and a trace pretty-printer.

One JSON object per task attempt. A retry INSIDE an attempt (the model re-asking a tool) stays in the same
record; a fresh trial is a new attempt with its own run_id.

Usage / cost reporting policy: `tokens.input|output` is the sum over every model request of the attempt, and
is null if ANY request in the attempt has no usage figure (a partial sum would look like a total).
`cost_usd` = tokens x prices.json (notional price for a local model) and is null whenever tokens are null.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

REQUIRED = {
    "task_id": str, "run_id": str, "status": str, "steps": int, "tool_calls": int,
    "tokens": dict, "wall_clock_ms": int, "trace": list,
}
NULLABLE = {"final_answer": (dict,), "cost_usd": (int, float), "error": (str,)}
STATUSES = {"completed", "malformed_reply", "step_limit", "model_error", "internal_error"}


def validate_record(rec: Any) -> list[str]:
    if not isinstance(rec, dict):
        return ["record must be an object"]
    problems = []
    for k, t in REQUIRED.items():
        if k not in rec:
            problems.append(f"missing '{k}'")
        elif isinstance(rec[k], bool) or not isinstance(rec[k], t):
            problems.append(f"'{k}' must be {t.__name__}")
    for k, ts in NULLABLE.items():
        if k not in rec:
            problems.append(f"missing '{k}'")
        elif rec[k] is not None and not isinstance(rec[k], ts):
            problems.append(f"'{k}' must be {ts[0].__name__} or null")
    if rec.get("status") not in STATUSES:
        problems.append(f"unknown status {rec.get('status')!r}")
    tk = rec.get("tokens")
    if isinstance(tk, dict):
        for k in ("input", "output"):
            if k not in tk or (tk[k] is not None and not isinstance(tk[k], int)):
                problems.append(f"tokens.{k} must be int or null")
    if rec.get("status") == "completed" and rec.get("final_answer") is None:
        problems.append("completed record needs final_answer")
    return problems


def append_record(path: str | pathlib.Path, rec: dict) -> None:
    problems = validate_record(rec)
    if problems:
        raise ValueError(f"invalid run record: {problems}")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_records(path: str | pathlib.Path) -> list[dict]:
    p = pathlib.Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def describe_trace(rec: dict) -> str:
    """Human-readable reconstruction of the model decisions and tool observations."""
    lines = [f"{rec['task_id']} / {rec['run_id']}: {rec['status']} ({rec['steps']} steps, "
             f"{rec['tool_calls']} tool executions, {rec['wall_clock_ms']} ms)"]
    for e in rec["trace"]:
        if "tool_call" in e:
            c = e["tool_call"]
            o = e["observation"]
            res = "ok" if o["ok"] else f"ERROR {o['error']['code']}"
            lines.append(f"  step {e['step']}: {c['name']}({json.dumps(c['arguments'])}) -> {c['call_id']} {res}")
        elif "final_answer" in e:
            lines.append(f"  step {e['step']}: final {json.dumps(e['final_answer'])}")
        else:
            lines.append(f"  step {e['step']}: {e.get('error', 'no action')}")
    return "\n".join(lines)
