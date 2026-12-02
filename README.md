# Lecture 03: three-tool notice agent, scripted tests, local-model evaluation

A small agent loop over the Week 2 notice corpus (50 academic notices in `corpus/`), with
injectable model and tools, JSONL run records, offline tests, and a 20-task x 3-trial evaluation.

## Files

| File | Purpose |
|---|---|
| `loop.py` | The agent loop, reply validation, system prompt, reply schema. Knows nothing about Ollama or the corpus. |
| `tools.py` | `search_notices`, `get_notice`, `list_notices`, their contracts (`ToolSpec`), the corpus store, a fault-injecting fixture. |
| `models.py` | `OllamaModel` (local model) and `ScriptedModel` (test double that snapshots every request). |
| `records.py` | Run-record schema, JSONL writer/reader, trace pretty-printer. |
| `tasks.py` | The 20 task definitions, fixtures and code graders. |
| `evaluate.py` | One command: 20 tasks x 3 fresh trials = 60 attempts, metrics, `RESULTS.md`. |
| `dryrun.py` | Scripted stand-in used only by `--dry-run` (pipeline check, not a result). |
| `test_agent.py` | Offline `unittest` suite (3 required cases + 29 more). |
| `prices.json` | Notional token prices (same as Week 2). |
| `corpus/` | Week 2 notices + `answer_key.json` (copied, unchanged). |

## Setup

Python 3.10+, standard library only (no `pip install`). For the evaluation: Ollama running locally.

```
ollama pull qwen2.5:3b
```

## Commands

```
python -m unittest -v test_agent          # tests: no network, no model weights
python evaluate.py                        # the evaluation: 60 attempts on the local model
python evaluate.py --dry-run              # pipeline check with a scripted model (NOT a result)
```

`evaluate.py` writes `results/<timestamp>/`: `records.jsonl` (60 run records), `summary.json`,
`RESULTS.md` (metrics, failure reasons, median/p95, cost, reproduction config), `run_config.json`,
`system_prompt.txt`. If it is interrupted, re-run the same command with the same `--out-dir`
(`python evaluate.py --out-dir results/my_run`): finished attempts are skipped. Change the model,
prompt or settings => use a new `--out-dir`.

## Tool contracts

Arguments are validated before dispatch: unknown names, missing required arguments, wrong types
(a bool is not an integer) and out-of-range values make the reply `malformed_reply`; the handler never runs.

| Tool | Arguments | Result |
|---|---|---|
| `search_notices` | `query` string **required**; `limit` integer 1-20, optional, default 5 | `{"query", "total_matches", "returned", "matches": [{"id", "title"}]}`. A notice matches when all non-stopword query words appear in it (case-insensitive); sorted by id. |
| `get_notice` | `notice_id` string **required** | `{"id", "text"}` |
| `list_notices` | `limit` integer 1-50 **required**; `category` string, optional | `{"category", "total", "returned", "notices": [{"id", "title"}]}`, ascending id order, bounded by `limit`. |

Expected tool failures become structured error observations (the agent can recover):
`not_found` (get_notice), `empty_query` (search_notices), `unknown_category` (list_notices), `timeout` (any
`TimeoutError`). Titles are derived from the notice text (first sentence, <= 90 chars) because the corpus has no
title line. Categories are the Week 2 `notice_type` annotation of each notice.

## The loop (`loop.run_attempt`)

* Model reply = exactly one JSON object: `{"type":"tool_call","name":...,"arguments":{...}}` or
  `{"type":"final","answer":{...}}`. Ollama decoding is constrained to a schema built from the tool specs (Week 2:
  grammar-constrained output removes format failures); `parse_reply` still validates everything.
* Each tool result is fed back as a `user` message `{"observation": {"call_id", "tool", "ok", "result"|"error"}}`.
  `call_id` (`call_1`, `call_2`, ...) is assigned by the loop and ties the observation to its call.
* **Steps** = model requests, including the one that produces the final answer. `max_steps` is configurable
  (default 8). **Tool calls** = executions of a registered handler (a call that times out counts).
* Terminal statuses: `completed` (valid final answer, incl. valid ISO date), `malformed_reply`, `step_limit`
  (also when the last allowed step was a tool call), `model_error` (backend raised), `internal_error`
  (tool raised something that is not a `ToolError`/`TimeoutError`). Every attempt, however it ends, yields one record.

## Run record (one JSON line per attempt)

`task_id, run_id, status, final_answer, error, steps, tool_calls, tokens{input,output}, cost_usd,
wall_clock_ms, model, max_steps, trace[]` (+ `trial` and `grade{passed,reason}` added by the evaluation).
Each trace entry: `step`, `reply` (raw model text), `tool_call{call_id,name,arguments}`,
`observation{...}` or `final_answer`/`error`, plus `model_ms`/`tool_ms`.
`records.describe_trace(record)` prints the sequence of decisions and observations.

**Usage/cost policy.** `tokens` is the sum over all model requests of the attempt; it is `null` if any request
reported no usage (a partial sum would look like a total). `cost_usd` = tokens x `prices.json` (notional price
for a local model, same assumption as Week 2) and is `null` whenever tokens are `null`.
`wall_clock_ms` runs from the start of the attempt to its terminal state (model + tool time).

## Evaluation

20 tasks x 3 trials. Each trial: fresh conversation and a **fresh fixture** (a new store; the fault-injecting
fixture in T20 makes the first `get_notice` raise `TimeoutError`). Expected answers exist only in the `Task` object
used by the grader (never in prompts or tool results).

| Tasks | Kind | What it checks |
|---|---|---|
| T01-T05 | deadline among several dates | the action deadline, not the issue/start/fine date |
| T06-T07 | absent deadline | `deadline: null` (key must be present) |
| T08-T12 | direct lookup | issuing office; contact email (one with, one without) |
| T13-T16 | search by topic | `search_notices`; exact set of matching ids |
| T17-T18 | list | `list_notices` with category + limit, ordered ids |
| T19 | missing notice | structured `not_found` handled, `found: false` |
| T20 | recovery | tool timeout on first `get_notice`, agent retries |

Graders are Python code: the loop validates the answer shape and date format, the grader compares required fields
with the expected values and records `category: detail` (e.g. `wrong_deadline: gave the issue date instead of the
deadline`). Metrics over the 20 tasks: pass@3 = tasks with >= 1 passing trial / 20; pass^3 = tasks with 3 passing
trials / 20; per-trial pass rate = passing trials / 60. p95 uses the nearest-rank method.

## Design decisions (all configurable; change them if your brief says otherwise)

* Corpus, Ollama and the own token ledger/prices follow Week 2. The local model is `qwen2.5:3b` (`--model` to change): `qwen2.5:7b-instruct` ran 100% on CPU here and took 4-8 minutes per attempt.
* **Pilot note.** A 2-task pilot (T01, T19) with the first version of the tool descriptions showed the 3b model searching for a notice *id* with `search_notices` (ids are not in the notice text, so it always returned nothing) instead of calling `get_notice`. The tool descriptions were then clarified (search is over text, not ids; use `get_notice` when the id is known). The pilot runs are not part of the reported results, and the prompts, tasks and graders were not changed afterwards.
* Temperature is **0.3** and the seed is `1000 + trial`, so the three trials can differ. At temperature 0 with one
  seed the three trials would mostly repeat each other and pass@3 would equal pass^3. Set `--temperature 0` to
  see that.
* `max_steps` default 8; `num_ctx` 4096; `num_predict` 400 (`--max-steps`, `--num-ctx`, `--num-predict`).
* The final answer is a JSON object with the fields in `loop.FINAL_FIELDS`; an invalid answer (unknown field,
  non-ISO deadline) ends the attempt as `malformed_reply` with no second chance, as the assignment says.
* Ollama sometimes omits `prompt_eval_count` when it serves the prompt from its cache; those attempts get
  `tokens`/`cost_usd = null` rather than a guess.
* `corpus/` is a copy of the Week 2 files, so the evaluation reproduces regardless of the Week 2 folder.

## Reproducibility

`run_config.json` / `RESULTS.md` record: model, Ollama URL and options, per-trial seeds, `max_steps`, corpus version
(sha256 of notices + key), task-set hash, system-prompt hash, reply-schema hash, prices, Python and platform.

## Results

Generated by `evaluate.py` into `results/<timestamp>/RESULTS.md`; paste the final summary here after your run.
