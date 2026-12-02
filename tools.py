"""Corpus-backed tools for the notice agent: search_notices, get_notice, list_notices.

Every tool has a ToolSpec (argument names, types, required flags, ranges, result shape) so the loop can
validate calls before dispatch and the system prompt can be generated from one source of truth.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

STOPWORDS = {"a", "an", "the", "of", "on", "for", "in", "to", "about", "and", "or", "all"}
TITLE_MAX = 90


# ---------------------------------------------------------------- errors
class ToolError(Exception):
    """Expected, recoverable tool failure -> becomes a structured error observation."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class NoticeNotFound(ToolError):
    def __init__(self, notice_id: str):
        super().__init__("not_found", f"No notice with id '{notice_id}'.")


# ---------------------------------------------------------------- contracts
@dataclass(frozen=True)
class ArgSpec:
    name: str
    type: str                       # "string" | "integer"
    required: bool
    description: str
    minimum: int | None = None
    maximum: int | None = None
    default: Any = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: tuple[ArgSpec, ...]
    result: str                     # human-readable result shape
    errors: str                     # structured errors this tool can return


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    handler: Callable[..., dict]


def validate_arguments(spec: ToolSpec, arguments: Any) -> list[str]:
    """Return a list of problems (empty list = valid). Never raises."""
    if not isinstance(arguments, dict):
        return ["arguments must be a JSON object"]
    problems: list[str] = []
    known = {a.name: a for a in spec.args}
    for name in arguments:
        if name not in known:
            problems.append(f"unknown argument '{name}'")
    for a in spec.args:
        if a.name not in arguments:
            if a.required:
                problems.append(f"missing required argument '{a.name}'")
            continue
        v = arguments[a.name]
        if a.type == "string":
            if not isinstance(v, str):
                problems.append(f"argument '{a.name}' must be a string")
            elif not v.strip():
                problems.append(f"argument '{a.name}' must not be empty")
        elif a.type == "integer":
            if isinstance(v, bool) or not isinstance(v, int):
                problems.append(f"argument '{a.name}' must be an integer")
            else:
                if a.minimum is not None and v < a.minimum:
                    problems.append(f"argument '{a.name}' must be >= {a.minimum}")
                if a.maximum is not None and v > a.maximum:
                    problems.append(f"argument '{a.name}' must be <= {a.maximum}")
    return problems


SEARCH_SPEC = ToolSpec(
    "search_notices",
    "Full-text search over the TEXT of notices (ids are not part of the text, so searching for an id "
    "finds nothing). A notice matches when ALL query words appear in it (case-insensitive). "
    "Results are sorted by notice id. To read a notice whose id you already know, use get_notice.",
    (ArgSpec("query", "string", True, "search words, e.g. 'research ethics'"),
     ArgSpec("limit", "integer", False, "max results", 1, 20, 5)),
    '{"query": str, "total_matches": int, "returned": int, "matches": [{"id": str, "title": str}]}',
    "empty_query (query has no searchable words)",
)
GET_SPEC = ToolSpec(
    "get_notice",
    "Return the full text of one notice. Use this whenever the question names a notice id.",
    (ArgSpec("notice_id", "string", True, "notice id such as '004'"),),
    '{"id": str, "text": str}',
    "not_found (no such notice id)",
)
LIST_SPEC = ToolSpec(
    "list_notices",
    "List notices in ascending id order, optionally only one category.",
    (ArgSpec("limit", "integer", True, "max results", 1, 50),
     ArgSpec("category", "string", False, "one of the corpus categories, e.g. 'exam_schedule'")),
    '{"category": str|null, "total": int, "returned": int, "notices": [{"id": str, "title": str}]}',
    "unknown_category (category not in the corpus; message lists valid ones)",
)


# ---------------------------------------------------------------- corpus
def corpus_version(corpus_dir: str | pathlib.Path) -> str:
    """sha256 over every notice file + answer key, first 12 hex chars. Recorded for reproducibility."""
    d = pathlib.Path(corpus_dir)
    h = hashlib.sha256()
    for p in sorted((d / "notices").glob("*.txt")) + [d / "answer_key.json"]:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _title(text: str) -> str:
    """Title = first sentence of the body (the notice files have no title line)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    body = lines[3] if len(lines) > 3 else (lines[-1] if lines else "")
    first = re.split(r"(?<=[.!?])\s", body, maxsplit=1)[0]
    return first if len(first) <= TITLE_MAX else first[: TITLE_MAX - 3].rstrip() + "..."


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


class NoticeStore:
    """The mutable fixture the tools run on. Build a NEW instance for every trial."""

    def __init__(self, notices: Mapping[str, str], categories: Mapping[str, str]):
        self._notices = dict(notices)
        self._categories = dict(categories)
        self.calls: list[tuple[str, dict]] = []          # every tool execution, for inspection

    @classmethod
    def from_corpus(cls, corpus_dir: str | pathlib.Path) -> "NoticeStore":
        d = pathlib.Path(corpus_dir)
        notices = {p.stem: p.read_text() for p in sorted((d / "notices").glob("*.txt"))}
        key = json.loads((d / "answer_key.json").read_text())
        # Category metadata = the Week 2 `notice_type` annotation of each notice.
        return cls(notices, {nid: key[nid]["notice_type"] for nid in notices})

    @property
    def categories(self) -> list[str]:
        return sorted(set(self._categories.values()))

    def _entry(self, nid: str) -> dict:
        return {"id": nid, "title": _title(self._notices[nid])}

    # ---- tools
    def search_notices(self, query: str, limit: int = 5) -> dict:
        self.calls.append(("search_notices", {"query": query, "limit": limit}))
        terms = {w for w in _words(query) if w not in STOPWORDS}
        if not terms:
            raise ToolError("empty_query", "Query has no searchable words.")
        hits = [nid for nid in sorted(self._notices) if terms <= _words(self._notices[nid])]
        return {"query": query, "total_matches": len(hits), "returned": min(len(hits), limit),
                "matches": [self._entry(n) for n in hits[:limit]]}

    def get_notice(self, notice_id: str) -> dict:
        self.calls.append(("get_notice", {"notice_id": notice_id}))
        nid = notice_id.strip()
        if nid not in self._notices:
            raise NoticeNotFound(nid)
        return {"id": nid, "text": self._notices[nid]}

    def list_notices(self, limit: int, category: str | None = None) -> dict:
        self.calls.append(("list_notices", {"limit": limit, "category": category}))
        if category is not None and category not in self.categories:
            raise ToolError("unknown_category",
                            f"Unknown category '{category}'. Valid categories: {', '.join(self.categories)}.")
        ids = [n for n in sorted(self._notices) if category is None or self._categories[n] == category]
        return {"category": category, "total": len(ids), "returned": min(len(ids), limit),
                "notices": [self._entry(n) for n in ids[:limit]]}


class FlakyFirstGetStore(NoticeStore):
    """Fixture with a fault: the FIRST get_notice execution raises TimeoutError, later ones succeed."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._get_calls = 0

    def get_notice(self, notice_id: str) -> dict:
        self._get_calls += 1
        if self._get_calls == 1:
            self.calls.append(("get_notice", {"notice_id": notice_id}))
            raise TimeoutError("notice backend timed out")
        return super().get_notice(notice_id)


def build_registry(store: NoticeStore) -> dict[str, Tool]:
    return {
        "search_notices": Tool(SEARCH_SPEC, store.search_notices),
        "get_notice": Tool(GET_SPEC, store.get_notice),
        "list_notices": Tool(LIST_SPEC, store.list_notices),
    }
