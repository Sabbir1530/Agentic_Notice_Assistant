"""Model backends. Both are plain callables: model(messages) -> loop.ModelReply."""
from __future__ import annotations

import copy
import json
import urllib.request

from loop import ModelReply


class OllamaModel:
    """Local model through Ollama /api/chat. Decoding is constrained to `schema` (Week 2: grammar-constrained
    output removes format failures). Token usage comes from prompt_eval_count / eval_count; if Ollama omits
    either (it can, when the prompt is served from its cache) usage is reported as None, never guessed."""

    def __init__(self, model: str, schema: dict, url: str = "http://localhost:11434/api/chat",
                 options: dict | None = None, timeout: int = 600):
        self.model, self.schema, self.url, self.options, self.timeout = model, schema, url, options or {}, timeout

    def __call__(self, messages: list) -> ModelReply:
        body = {"model": self.model, "messages": messages, "stream": False,
                "format": self.schema, "options": self.options}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.load(r)
        return ModelReply(d["message"]["content"], d.get("prompt_eval_count"), d.get("eval_count"))


class ScriptedModel:
    """Test double: returns prepared replies in order and snapshots every request it receives.

    `requests[i]` is a deep copy of the messages sent on model request i, so later changes to the live
    conversation cannot alter earlier snapshots. Running out of replies raises AssertionError."""

    def __init__(self, replies: list):
        self._replies = list(replies)
        self.requests: list[list[dict]] = []

    def __call__(self, messages: list) -> ModelReply:
        self.requests.append(copy.deepcopy(messages))
        if len(self.requests) > len(self._replies):
            raise AssertionError("ScriptedModel received more requests than scripted replies")
        r = self._replies[len(self.requests) - 1]
        return r if isinstance(r, ModelReply) else ModelReply(r)

    @property
    def unused(self) -> int:
        return len(self._replies) - len(self.requests)
