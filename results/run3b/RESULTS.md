# Evaluation results

## Metrics

| Metric | Value | Count |
|---|---|---|
| pass@3 | 0.800 | 16 / 20 tasks |
| pass^3 | 0.550 | 11 / 20 tasks |
| per-trial pass rate | 0.650 | 39 / 60 trials |

## Elapsed time per attempt

median 26595.5 ms, p95 (nearest rank) 58319 ms, max 78059 ms

## Cost and tokens

Notional cost (prices.json x tokens): total 0.014787000000000002 USD over 60 priced attempts; 0 attempts have cost null (usage not reported). Tokens: 132015 in / 5285 out.

## Terminal statuses

completed: 48, malformed_reply: 12

## Common failure reasons

| Reason | Failed trials | Example tasks |
|---|---|---|
| malformed_reply | 12 | T05, T06, T13, T13, T13 |
| hallucinated_deadline | 3 | T06, T07, T07 |
| missing_field | 2 | T02, T02 |
| wrong_deadline | 2 | T02, T20 |
| missed_deadline | 2 | T04, T05 |

## Pass rate by task kind

| Kind | Per-trial pass rate |
|---|---|
| deadline_absent | 0.333 |
| deadline_multi_date | 0.600 |
| direct_lookup | 1.000 |
| list | 1.000 |
| missing | 1.000 |
| recovery | 0.333 |
| search | 0.250 |

## Per task

| Task | Kind | Passes |
|---|---|---|
| T01 | deadline_multi_date | 3/3 |
| T02 | deadline_multi_date | 0/3 |
| T03 | deadline_multi_date | 3/3 |
| T04 | deadline_multi_date | 2/3 |
| T05 | deadline_multi_date | 1/3 |
| T06 | deadline_absent | 1/3 |
| T07 | deadline_absent | 1/3 |
| T08 | direct_lookup | 3/3 |
| T09 | direct_lookup | 3/3 |
| T10 | direct_lookup | 3/3 |
| T11 | direct_lookup | 3/3 |
| T12 | direct_lookup | 3/3 |
| T13 | search | 0/3 |
| T14 | search | 0/3 |
| T15 | search | 0/3 |
| T16 | search | 3/3 |
| T17 | list | 3/3 |
| T18 | list | 3/3 |
| T19 | missing | 3/3 |
| T20 | recovery | 1/3 |

## Reproduce

```json
{
  "dry_run": false,
  "model": "qwen2.5:3b",
  "ollama_url": "http://localhost:11434/api/chat",
  "options": {
    "temperature": 0.3,
    "num_ctx": 4096,
    "num_predict": 400
  },
  "seeds": [
    1001,
    1002,
    1003
  ],
  "trials": 3,
  "max_steps": 8,
  "corpus_version": "0e42d7b3ca75",
  "tasks_version": "226e74bad369",
  "task_ids": [
    "T01",
    "T02",
    "T03",
    "T04",
    "T05",
    "T06",
    "T07",
    "T08",
    "T09",
    "T10",
    "T11",
    "T12",
    "T13",
    "T14",
    "T15",
    "T16",
    "T17",
    "T18",
    "T19",
    "T20"
  ],
  "system_prompt_sha256": "b6b471b1081850ef",
  "reply_schema_sha256": "e091b718b6f67afd",
  "prices": {
    "note": "Notional USD per 1M tokens for a local model. Edit to change the pricing assumption; state it in your report.",
    "input_per_mtok": 0.1,
    "output_per_mtok": 0.3
  },
  "python": "3.14.5",
  "platform": "Windows-11-10.0.26200-SP0"
}
```
