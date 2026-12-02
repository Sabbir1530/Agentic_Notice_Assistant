"""PIPELINE CHECK ONLY (--dry-run): a scripted model that replays each task's reference plan and then answers.
It is not a language model; results produced with it say nothing about the local model."""
from __future__ import annotations

import json

from loop import ModelReply
from tasks import Task


def _answer(task: Task, wrong: bool) -> dict:
    if task.match == "missing":
        return {"found": False}
    ans = dict(task.expected)
    if wrong:                                          # inject a deliberate failure to exercise the grader
        f = next(iter(ans))
        v = ans[f]
        ans[f] = ([*v, "999"] if isinstance(v, list) else "1999-01-01" if v is None else task.distractors[0][1]
                  if task.distractors and f == task.distractors[0][0] else "WRONG")
    return ans


class PlanModel:
    def __init__(self, task: Task, trial: int, task_index: int):
        self.task, self.step = task, 0
        self.wrong = trial == 2 and task_index % 5 == 4

    def __call__(self, messages):
        plan = self.task.plan
        if self.step < len(plan):
            name, args = plan[self.step]
            text = json.dumps({"type": "tool_call", "name": name, "arguments": args})
        else:
            text = json.dumps({"type": "final", "answer": _answer(self.task, self.wrong)})
        self.step += 1
        size = sum(len(m["content"]) for m in messages)
        return ModelReply(text, input_tokens=size // 4, output_tokens=len(text) // 4)
