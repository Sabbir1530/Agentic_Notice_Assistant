"""The agent loop: model -> validated reply -> dispatch tool -> observation -> ... -> terminal status.

The model is an injectable callable:  model(messages: list[dict]) -> ModelReply
Tools are an injectable mapping:      {name: Tool(spec, handler)}
Nothing in this file knows about Ollama, the corpus, or the test double.

Stop conditions (each model request counts as one step, including the one that produces the final answer):
  completed         valid final answer
  malformed_reply   unparseable reply / unknown tool / invalid arguments / invalid final answer
  step_limit        max_steps model requests used without a valid final answer
  model_error       the model callable raised (e.g. server unreachable)
  internal_error    a tool raised an exception that is NOT an expected ToolError/TimeoutError
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Mapping

from tools import Tool, ToolError, validate_arguments

COMPLETED, MALFORMED, STEP_LIMIT = "completed", "malformed_reply", "step_limit"
MODEL_ERROR, INTERNAL_ERROR = "model_error", "internal_error"

# final-answer contract: field -> short type description
FINAL_FIELDS = {
    "found": "boolean - false when the notice the question asks about does not exist",
    "notice_ids": "array of strings - notice ids",
    "deadline": "string|null - ISO date YYYY-MM-DD by which the audience must act, null if none",
    "issuing_office": "string|null",
    "contact_email": "string|null",
}


@dataclass
class ModelReply:
    text: str
    input_tokens: int | None = None      # None = the backend did not report usage
    output_tokens: int | None = None


Model = Callable[[list], ModelReply]


# ---------------------------------------------------------------- validation
def validate_final_answer(answer: Any) -> list[str]:
    if not isinstance(answer, dict) or not answer:
        return ["answer must be a non-empty JSON object"]
    problems = []
    for k, v in answer.items():
        if k not in FINAL_FIELDS:
            problems.append(f"unknown answer field '{k}'")
        elif k == "found":
            if not isinstance(v, bool):
                problems.append("'found' must be a boolean")
        elif k == "notice_ids":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                problems.append("'notice_ids' must be an array of strings")
        else:
            if v is not None and not isinstance(v, str):
                problems.append(f"'{k}' must be a string or null")
            elif k == "deadline" and isinstance(v, str):
                try:
                    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                        raise ValueError
                    date.fromisoformat(v)
                except ValueError:
                    problems.append("'deadline' must be an ISO date YYYY-MM-DD or null")
    return problems


@dataclass
class Parsed:
    kind: str | None = None              # "tool_call" | "final"
    name: str | None = None
    arguments: dict | None = None
    answer: dict | None = None
    error: str | None = None


def parse_reply(text: str, tools: Mapping[str, Tool]) -> Parsed:
    try:
        obj = json.loads(text)
    except (TypeError, ValueError) as e:
        return Parsed(error=f"invalid_json: {e}")
    if not isinstance(obj, dict):
        return Parsed(error="reply_not_object: reply must be a JSON object")
    kind = obj.get("type")
    if kind == "tool_call":
        extra = set(obj) - {"type", "name", "arguments"}
        if extra:
            return Parsed(error=f"unexpected_keys: {sorted(extra)} in a tool_call reply")
        name = obj.get("name")
        if not isinstance(name, str) or name not in tools:
            return Parsed(error=f"unknown_tool: {name!r} is not registered")
        args = obj.get("arguments", {})
        problems = validate_arguments(tools[name].spec, args)
        if problems:
            return Parsed(error=f"invalid_arguments: {'; '.join(problems)}")
        return Parsed(kind="tool_call", name=name, arguments=args)
    if kind == "final":
        extra = set(obj) - {"type", "answer"}
        if extra:
            return Parsed(error=f"unexpected_keys: {sorted(extra)} in a final reply")
        problems = validate_final_answer(obj.get("answer"))
        if problems:
            return Parsed(error=f"invalid_final_answer: {'; '.join(problems)}")
        return Parsed(kind="final", answer=obj["answer"])
    return Parsed(error=f"unknown_reply_type: {kind!r} (expected 'tool_call' or 'final')")


# ---------------------------------------------------------------- prompt + schema
def tool_docs(tools: Mapping[str, Tool]) -> str:
    out = []
    for t in tools.values():
        s = t.spec
        args = ", ".join(
            f"{a.name}: {a.type}" + (f" ({a.minimum}-{a.maximum})" if a.minimum is not None else "")
            + (" [required]" if a.required else f" [optional{'' if a.default is None else f', default {a.default}'}]")
            for a in s.args)
        out.append(f"- {s.name}({args})\n    {s.description}\n    returns {s.result}\n    errors: {s.errors}")
    return "\n".join(out)


def build_system_prompt(tools: Mapping[str, Tool]) -> str:
    fields = "\n".join(f"- {k}: {v}" for k, v in FINAL_FIELDS.items())
    return f"""You answer questions about a fixed corpus of university notices. Use ONLY the tools below.

Tools:
{tool_docs(tools)}

Reply format: every reply must be exactly ONE JSON object and nothing else.
To call a tool:   {{"type": "tool_call", "name": "<tool name>", "arguments": {{...}}}}
To give the final answer:   {{"type": "final", "answer": {{...}}}}

After each tool call you receive an observation message:
{{"observation": {{"call_id": "...", "tool": "...", "ok": true, "result": ...}}}}  or  ok=false with "error": {{"code", "message"}}.
If ok is false, read the error and recover (retry, or try another approach).

Final answer fields (include only the fields the question asks for):
{fields}

Rules:
- Never guess. Read the notice text with get_notice before answering questions about its content.
- Notices often contain several dates. Return the date the question asks for, as ISO YYYY-MM-DD.
- If the notice the question asks about does not exist, answer {{"found": false}}.
- List answers use ascending notice id order unless the question says otherwise."""


def reply_schema(tools: Mapping[str, Tool]) -> dict:
    """JSON schema that constrains decoding (Ollama `format`). Semantic validation still happens in parse_reply."""
    arg_props: dict = {}
    for t in tools.values():
        for a in t.spec.args:
            arg_props[a.name] = {"type": a.type}
    ans_props = {
        "found": {"type": "boolean"},
        "notice_ids": {"type": "array", "items": {"type": "string"}},
        "deadline": {"type": ["string", "null"]},
        "issuing_office": {"type": ["string", "null"]},
        "contact_email": {"type": ["string", "null"]},
    }
    return {"type": "object", "additionalProperties": False, "required": ["type"],
            "properties": {
                "type": {"type": "string", "enum": ["tool_call", "final"]},
                "name": {"type": "string", "enum": list(tools)},
                "arguments": {"type": "object", "properties": arg_props, "additionalProperties": False},
                "answer": {"type": "object", "properties": ans_props, "additionalProperties": False}}}


# ---------------------------------------------------------------- the loop
def _observation_message(obs: dict) -> dict:
    return {"role": "user", "content": json.dumps({"observation": obs}, ensure_ascii=False)}


def _execute(call_id: str, name: str, arguments: dict, tools: Mapping[str, Tool]) -> dict:
    """Run one tool. Expected failures become structured error observations; anything else propagates."""
    try:
        result = tools[name].handler(**arguments)
        return {"call_id": call_id, "tool": name, "ok": True, "result": result}
    except ToolError as e:
        return {"call_id": call_id, "tool": name, "ok": False, "error": {"code": e.code, "message": str(e)}}
    except TimeoutError as e:
        return {"call_id": call_id, "tool": name, "ok": False,
                "error": {"code": "timeout", "message": str(e) or "tool timed out"}}


def run_attempt(*, task_id: str, run_id: str, prompt: str, model: Model, tools: Mapping[str, Tool],
                max_steps: int = 8, system_prompt: str | None = None, prices: Mapping[str, float] | None = None,
                model_name: str | None = None, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Run ONE attempt (a fresh conversation) and return its run record (see records.py)."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    messages = [{"role": "system", "content": system_prompt or build_system_prompt(tools)},
                {"role": "user", "content": prompt}]
    trace: list[dict] = []
    steps = tool_calls = 0
    tok_in = tok_out = 0
    usage_complete = True
    status, final, error = None, None, None
    started = clock()
    try:
        while steps < max_steps:
            steps += 1
            entry: dict = {"step": steps}
            trace.append(entry)
            t0 = clock()
            try:
                reply = model(messages)
            except Exception as e:                                       # transport / backend failure
                usage_complete = False
                status, error = MODEL_ERROR, f"{type(e).__name__}: {e}"
                entry["error"] = error
                break
            entry["model_ms"] = int(round((clock() - t0) * 1000))
            entry["reply"] = reply.text
            if reply.input_tokens is None or reply.output_tokens is None:
                usage_complete = False
            else:
                tok_in += reply.input_tokens
                tok_out += reply.output_tokens
            messages.append({"role": "assistant", "content": reply.text})

            parsed = parse_reply(reply.text, tools)
            if parsed.error:
                status, error = MALFORMED, parsed.error
                entry["error"] = error
                break
            if parsed.kind == "final":
                status, final = COMPLETED, parsed.answer
                entry["final_answer"] = final
                break

            tool_calls += 1                                              # one execution of a registered tool
            call_id = f"call_{tool_calls}"
            entry["tool_call"] = {"call_id": call_id, "name": parsed.name, "arguments": parsed.arguments}
            t1 = clock()
            obs = _execute(call_id, parsed.name, parsed.arguments, tools)
            entry["tool_ms"] = int(round((clock() - t1) * 1000))
            entry["observation"] = obs
            messages.append(_observation_message(obs))
        else:
            status = STEP_LIMIT
            error = f"no valid final answer within {max_steps} model requests"
    except Exception as e:                                               # unexpected tool crash
        status, error = INTERNAL_ERROR, f"{type(e).__name__}: {e}"
        trace[-1]["error"] = error

    wall_ms = int(round((clock() - started) * 1000))
    tokens = {"input": tok_in if usage_complete else None, "output": tok_out if usage_complete else None}
    cost = None
    if prices and usage_complete:
        cost = (tok_in * prices["input_per_mtok"] + tok_out * prices["output_per_mtok"]) / 1e6
    return {"task_id": task_id, "run_id": run_id, "status": status, "final_answer": final, "error": error,
            "steps": steps, "tool_calls": tool_calls, "tokens": tokens, "cost_usd": cost,
            "wall_clock_ms": wall_ms, "model": model_name, "max_steps": max_steps, "trace": trace}
