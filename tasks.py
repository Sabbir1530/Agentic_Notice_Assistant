"""The 20 evaluation tasks, their fixtures and the Python code graders.

Expected answers are derived from the Week 2 corpus (answer_key.json / notice text) and live ONLY in the Task
object used by the grader. They are never put in a prompt, in the system prompt, or in a tool result
(the tools expose the notice text and the `notice_type` category, nothing else from the key)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import asdict, dataclass

from tools import FlakyFirstGetStore, NoticeStore

FIXTURES = {"clean": NoticeStore, "flaky_first_get": FlakyFirstGetStore}


def make_fixture(name: str, corpus_dir) -> NoticeStore:
    """Build a FRESH store (mutable fixture reset) for one trial."""
    base = NoticeStore.from_corpus(corpus_dir)
    cls = FIXTURES[name]
    return cls(base._notices, base._categories)


@dataclass(frozen=True)
class Task:
    id: str
    kind: str                      # direct_lookup | deadline_multi_date | deadline_absent | search | list | missing | recovery
    prompt: str
    fixture: str
    expected: dict                 # grader-only
    match: str                     # "fields" | "set" | "list" | "missing"
    tools: tuple                   # tools this task is meant to exercise
    plan: tuple = ()               # reference tool-call plan, used ONLY by --dry-run
    distractors: tuple = ()        # ((field, wrong_value, explanation), ...) grader-only


def build_tasks(corpus_dir) -> list[Task]:
    d = pathlib.Path(corpus_dir)
    key = json.loads((d / "answer_key.json").read_text())
    text = {p.stem: p.read_text() for p in (d / "notices").glob("*.txt")}
    ids = sorted(key)
    of_type = lambda t: [i for i in ids if key[i]["notice_type"] == t]
    with_dl = lambda t: [i for i in of_type(t) if key[i]["deadline"]]
    no_dl = lambda t: [i for i in of_type(t) if not key[i]["deadline"]]
    matching = lambda phrase: [i for i in ids if phrase.lower() in text[i].lower()]

    def deadline_q(i):
        return (f"What is the deadline for the action students must take in notice {i}? Answer with the field "
                f"deadline as an ISO date (YYYY-MM-DD), or null if the notice states no deadline.")

    def dl_task(tid, kind, i, fixture="clean", plan=None):
        dist = (("deadline", key[i]["issue_date"], "gave the issue date instead of the deadline"),)
        return Task(tid, kind, deadline_q(i), fixture, {"deadline": key[i]["deadline"]}, "fields",
                    ("get_notice",), plan or (("get_notice", {"notice_id": i}),), dist)

    def office_task(tid, i):
        return Task(tid, "direct_lookup", f"Which office issued notice {i}? Answer with the field issuing_office.",
                    "clean", {"issuing_office": key[i]["issuing_office"]}, "fields", ("get_notice",),
                    (("get_notice", {"notice_id": i}),))

    def email_task(tid, i):
        return Task(tid, "direct_lookup", f"What contact email is given in notice {i}? Answer with the field "
                    f"contact_email, or null if the notice gives none.", "clean",
                    {"contact_email": key[i]["contact_email"]}, "fields", ("get_notice",),
                    (("get_notice", {"notice_id": i}),))

    def search_task(tid, description, phrase):
        return Task(tid, "search", f"Find all notices about {description}. Answer with the field notice_ids.",
                    "clean", {"notice_ids": matching(phrase)}, "set", ("search_notices", "get_notice"),
                    (("search_notices", {"query": phrase}),))

    def list_task(tid, n, cat):
        return Task(tid, "list", f"List the IDs of the first {n} notices in the category {cat}, in ascending ID "
                    f"order. Answer with the field notice_ids.", "clean",
                    {"notice_ids": of_type(cat)[:n]}, "list", ("list_notices",),
                    (("list_notices", {"limit": n, "category": cat}),))

    first_email = next(i for i in ids if key[i]["contact_email"])
    first_no_email = next(i for i in ids if not key[i]["contact_email"])
    missing_id = "099"
    assert missing_id not in key

    tasks = [
        dl_task("T01", "deadline_multi_date", with_dl("admission")[0]),
        dl_task("T02", "deadline_multi_date", with_dl("scholarship")[0]),
        dl_task("T03", "deadline_multi_date", with_dl("fee_deadline")[0]),
        dl_task("T04", "deadline_multi_date", with_dl("event")[0]),
        dl_task("T05", "deadline_multi_date", with_dl("result_publication")[0]),
        dl_task("T06", "deadline_absent", no_dl("holiday")[0]),
        dl_task("T07", "deadline_absent", no_dl("exam_schedule")[0]),
        office_task("T08", of_type("event")[1]),
        office_task("T09", of_type("class_suspension")[0]),
        office_task("T10", of_type("admission")[1]),
        email_task("T11", first_email),
        email_task("T12", first_no_email),
        search_task("T13", "a seminar on research ethics", "research ethics"),
        search_task("T14", "a seminar on machine learning", "machine learning"),
        search_task("T15", "a university closure for Founders Day", "Founders Day"),
        search_task("T16", "classes suspended because of a power outage", "power outage"),
        list_task("T17", 5, "exam_schedule"),
        list_task("T18", 3, "holiday"),
        Task("T19", "missing", deadline_q(missing_id), "clean", {"found": False}, "missing", ("get_notice",),
             (("get_notice", {"notice_id": missing_id}),)),
        dl_task("T20", "recovery", with_dl("scholarship")[1], fixture="flaky_first_get",
                plan=(("get_notice", {"notice_id": with_dl("scholarship")[1]}),
                      ("get_notice", {"notice_id": with_dl("scholarship")[1]}))),
    ]
    assert len(tasks) == 20 and len({t.id for t in tasks}) == 20
    for t in tasks:                                   # every tool is exercised, no expected answer in prompts
        assert t.fixture in FIXTURES
    assert {x for t in tasks for x in t.tools} == {"search_notices", "get_notice", "list_notices"}
    return tasks


def tasks_hash(tasks: list[Task]) -> str:
    return hashlib.sha256(json.dumps([asdict(t) for t in tasks], sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- graders
def _fail(category: str, detail: str) -> tuple[bool, str]:
    return False, f"{category}: {detail}"


def grade(task: Task, record: dict, notice_text: dict | None = None) -> tuple[bool, str]:
    """Code grader: returns (passed, 'category: detail'). The category is the text before the first colon."""
    if record["status"] != "completed":
        return _fail(record["status"], f"attempt ended with status {record['status']} "
                                       f"after {record['steps']} steps ({record.get('error')})")
    ans = record["final_answer"]

    if task.match == "missing":
        if ans.get("found") is not False:
            return _fail("missing_not_reported", f"expected found=false, got found={ans.get('found')!r}")
        if any(ans.get(k) not in (None, []) for k in ("deadline", "issuing_office", "contact_email", "notice_ids")):
            return _fail("hallucinated_value", f"reported found=false but also gave values: {ans}")
        return True, "ok: reported the notice as missing"

    for field in task.expected:
        if field not in ans:
            return _fail("missing_field", f"answer has no '{field}' field")

    if task.match == "fields":
        for field, want in task.expected.items():
            got = ans[field]
            if got == want:
                continue
            for dfield, dval, why in task.distractors:
                if field == dfield and got == dval:
                    return _fail(f"wrong_{field}", f"{why} (got {got}, expected {want})")
            if want is None:
                return _fail(f"hallucinated_{field}", f"expected null but got {got!r}")
            if got is None:
                return _fail(f"missed_{field}", f"expected {want!r} but got null")
            return _fail(f"wrong_{field}", f"expected {want!r}, got {got!r}")
        return True, "ok: all required fields match"

    got, want = ans["notice_ids"], task.expected["notice_ids"]
    if task.match == "set":
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        if len(got) != len(set(got)):
            return _fail("duplicate_ids", f"notice_ids contains duplicates: {got}")
        if missing or extra:
            return _fail("wrong_notice_ids", f"missing {missing}, unexpected {extra}")
        return True, "ok: notice_ids match as a set"
    if task.match == "list":
        if got != want:
            return _fail("wrong_notice_ids", f"expected {want} in order, got {got}")
        return True, "ok: notice_ids match in order"
    raise ValueError(f"unknown match mode {task.match}")
