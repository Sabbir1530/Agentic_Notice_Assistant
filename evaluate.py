"""Evaluate the local model: 20 tasks x 3 fresh trials = 60 attempts, one command.

    python evaluate.py                                  # real run on the local Ollama model
    python evaluate.py --out-dir results/my_run         # re-run the SAME command to resume after an interruption
    python evaluate.py --summarize-only --out-dir ...   # rebuild summary files from an existing records.jsonl
    python evaluate.py --dry-run                        # pipeline check with a scripted model (NOT a real result)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import platform
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime

import loop
import tasks as T
from models import OllamaModel
from records import append_record, read_records
from tools import build_registry, corpus_version


def percentile_nearest_rank(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def summarize(records: list[dict], task_list: list[T.Task], trials: int) -> dict:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_task[r["task_id"]].append(r)
    n_tasks = len(task_list)
    passed = lambda rs: [r["grade"]["passed"] for r in rs]
    pass_at = sum(1 for t in task_list if any(passed(by_task[t.id])))
    pass_all = sum(1 for t in task_list if len(by_task[t.id]) >= trials and all(passed(by_task[t.id])))
    n_trials = len(records)
    ok_trials = sum(r["grade"]["passed"] for r in records)
    reasons = Counter(r["grade"]["reason"].split(":")[0] for r in records if not r["grade"]["passed"])
    examples = {c: [r["task_id"] for r in records if not r["grade"]["passed"]
                    and r["grade"]["reason"].startswith(c + ":")][:5] for c in reasons}
    ms = [r["wall_clock_ms"] for r in records]
    costs = [r["cost_usd"] for r in records if r["cost_usd"] is not None]
    toks = [r["tokens"] for r in records if r["tokens"]["input"] is not None]
    kinds: dict[str, list[bool]] = defaultdict(list)
    kind_of = {t.id: t.kind for t in task_list}
    for r in records:
        kinds[kind_of[r["task_id"]]].append(r["grade"]["passed"])
    return {
        "complete": n_trials == n_tasks * trials,
        "tasks": n_tasks, "trials_per_task": trials, "attempts": n_trials,
        f"pass@{trials}": pass_at / n_tasks, f"pass^{trials}": pass_all / n_tasks,
        "per_trial_pass_rate": ok_trials / n_trials if n_trials else None,
        "counts": {f"tasks_with_>=1_pass": pass_at, f"tasks_with_{trials}_passes": pass_all,
                   "successful_trials": ok_trials, "trials": n_trials},
        "status_counts": dict(Counter(r["status"] for r in records)),
        "failure_reasons": dict(reasons.most_common()), "failure_examples": examples,
        "elapsed_ms": {"median": statistics.median(ms) if ms else None,
                       "p95_nearest_rank": percentile_nearest_rank(ms, 95) if ms else None,
                       "max": max(ms) if ms else None},
        "steps_mean": statistics.mean(r["steps"] for r in records) if records else None,
        "tool_calls_mean": statistics.mean(r["tool_calls"] for r in records) if records else None,
        "tokens": {"input_total": sum(t["input"] for t in toks), "output_total": sum(t["output"] for t in toks),
                   "attempts_with_usage": len(toks), "attempts_without_usage": n_trials - len(toks)},
        "cost_usd": {"total_where_available": sum(costs) if costs else None,
                     "attempts_priced": len(costs), "attempts_unpriced": n_trials - len(costs)},
        "pass_rate_by_task_kind": {k: sum(v) / len(v) for k, v in sorted(kinds.items())},
        "per_task": {t.id: {"kind": t.kind, "passes": sum(passed(by_task[t.id])), "trials": len(by_task[t.id])}
                     for t in task_list},
    }


def write_results_md(path: pathlib.Path, s: dict, cfg: dict) -> None:
    k = cfg["trials"]
    fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
    L = ["# Evaluation results", ""]
    if not s["complete"]:
        L += [f"> **Incomplete run: {s['attempts']} of {s['tasks'] * k} attempts.**", ""]
    if cfg.get("dry_run"):
        L += ["> **DRY RUN with a scripted model - these numbers say nothing about the local model.**", ""]
    L += ["## Metrics", "", "| Metric | Value | Count |", "|---|---|---|",
          f"| pass@{k} | {fmt(s[f'pass@{k}'])} | {s['counts']['tasks_with_>=1_pass']} / {s['tasks']} tasks |",
          f"| pass^{k} | {fmt(s[f'pass^{k}'])} | {s['counts'][f'tasks_with_{k}_passes']} / {s['tasks']} tasks |",
          f"| per-trial pass rate | {fmt(s['per_trial_pass_rate'])} | {s['counts']['successful_trials']} / "
          f"{s['counts']['trials']} trials |", "",
          "## Elapsed time per attempt", "",
          f"median {s['elapsed_ms']['median']} ms, p95 (nearest rank) {s['elapsed_ms']['p95_nearest_rank']} ms, "
          f"max {s['elapsed_ms']['max']} ms", "",
          "## Cost and tokens", "",
          f"Notional cost (prices.json x tokens): total {s['cost_usd']['total_where_available']} USD over "
          f"{s['cost_usd']['attempts_priced']} priced attempts; {s['cost_usd']['attempts_unpriced']} attempts have "
          f"cost null (usage not reported). Tokens: {s['tokens']['input_total']} in / "
          f"{s['tokens']['output_total']} out.", "",
          "## Terminal statuses", "", ", ".join(f"{a}: {b}" for a, b in s["status_counts"].items()), "",
          "## Common failure reasons", ""]
    if s["failure_reasons"]:
        L += ["| Reason | Failed trials | Example tasks |", "|---|---|---|"]
        L += [f"| {r} | {n} | {', '.join(s['failure_examples'][r])} |" for r, n in s["failure_reasons"].items()]
    else:
        L += ["No failed trials."]
    L += ["", "## Pass rate by task kind", "", "| Kind | Per-trial pass rate |", "|---|---|"]
    L += [f"| {a} | {b:.3f} |" for a, b in s["pass_rate_by_task_kind"].items()]
    L += ["", "## Per task", "", "| Task | Kind | Passes |", "|---|---|---|"]
    L += [f"| {a} | {v['kind']} | {v['passes']}/{v['trials']} |" for a, v in s["per_task"].items()]
    L += ["", "## Reproduce", "", "```json", json.dumps(cfg, indent=2), "```", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--ollama-url", default="http://localhost:11434/api/chat")
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--prices", default="prices.json")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed-base", type=int, default=1000, help="trial t uses seed seed_base + t")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--num-predict", type=int, default=400)
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per model request")
    ap.add_argument("--only", help="comma-separated task ids (smoke test); default all 20")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    task_list = T.build_tasks(a.corpus)
    if a.only:
        wanted = set(a.only.split(","))
        task_list = [t for t in task_list if t.id in wanted]
    out = pathlib.Path(a.out_dir or f"results/{'dryrun_' if a.dry_run else ''}{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "records.jsonl"

    registry_for_prompt = build_registry(T.make_fixture("clean", a.corpus))
    system_prompt = loop.build_system_prompt(registry_for_prompt)
    schema = loop.reply_schema(registry_for_prompt)
    options = {"temperature": a.temperature, "num_ctx": a.num_ctx, "num_predict": a.num_predict}
    cfg = {"dry_run": a.dry_run, "model": "scripted-plan-model" if a.dry_run else a.model,
           "ollama_url": a.ollama_url, "options": options, "seeds": [a.seed_base + t for t in range(1, a.trials + 1)],
           "trials": a.trials, "max_steps": a.max_steps, "corpus_version": corpus_version(a.corpus),
           "tasks_version": T.tasks_hash(T.build_tasks(a.corpus)), "task_ids": [t.id for t in task_list],
           "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest()[:16],
           "reply_schema_sha256": hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()[:16],
           "prices": json.loads(pathlib.Path(a.prices).read_text()), "python": sys.version.split()[0],
           "platform": platform.platform()}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    (out / "system_prompt.txt").write_text(system_prompt, encoding="utf-8")

    if not a.summarize_only:
        done = {(r["task_id"], r["trial"]) for r in read_records(records_path)}
        prices = {k: cfg["prices"][k] for k in ("input_per_mtok", "output_per_mtok")}
        total = len(task_list) * a.trials
        n = 0
        for ti, task in enumerate(task_list):
            for trial in range(1, a.trials + 1):
                n += 1
                if (task.id, trial) in done:
                    continue                                    # resume: this attempt is already recorded
                store = T.make_fixture(task.fixture, a.corpus)   # fresh mutable fixture every trial
                if a.dry_run:
                    from dryrun import PlanModel
                    model = PlanModel(task, trial, ti)
                else:
                    model = OllamaModel(a.model, schema, a.ollama_url,
                                        {**options, "seed": a.seed_base + trial}, a.timeout)
                rec = loop.run_attempt(task_id=task.id, run_id=f"{task.id}-t{trial}-{uuid.uuid4().hex[:8]}",
                                       prompt=task.prompt, model=model, tools=build_registry(store),
                                       max_steps=a.max_steps, system_prompt=system_prompt, prices=prices,
                                       model_name=cfg["model"])
                passed, reason = T.grade(task, rec)
                rec["trial"] = trial
                rec["grade"] = {"passed": passed, "reason": reason}
                append_record(records_path, rec)
                print(f"[{n:2d}/{total}] {task.id} trial {trial}: {'PASS' if passed else 'FAIL'} "
                      f"({rec['status']}, {rec['steps']} steps, {rec['wall_clock_ms']} ms) {'' if passed else reason}",
                      flush=True)

    records = read_records(records_path)
    summary = summarize(records, task_list, a.trials)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_results_md(out / "RESULTS.md", summary, cfg)
    print(f"\npass@{a.trials}={summary[f'pass@{a.trials}']:.3f}  pass^{a.trials}={summary[f'pass^{a.trials}']:.3f}  "
          f"per-trial={summary['per_trial_pass_rate']:.3f}  ->  {out}/RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
