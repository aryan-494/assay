"""SIMULATED rerankers for tests. None of these is a real model: they prove the plumbing (pool, ordering, validation, latency),
not that any real cross-encoder improves retrieval."""
from __future__ import annotations

import re
import time

_WORD = re.compile(r"[a-z0-9\-]+")


def words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class OverlapReranker:
    """Score = fraction of the question's distinct words present in the passage (deterministic, no model)."""
    name, model_id = "simulated", "simulated-overlap"

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def score(self, query, passages):
        self.seen.append(list(passages))
        q = words(query)
        return [len(q & words(p)) / max(1, len(q)) for p in passages]


class OracleReranker:
    """Gives 1.0 to passages containing `marker` and 0.0 to the rest: a perfect-judge stand-in for 'a good model'."""
    name, model_id = "simulated", "simulated-oracle"

    def __init__(self, marker: str) -> None:
        self.marker, self.seen = marker, []

    def score(self, query, passages):
        self.seen.append(list(passages))
        return [1.0 if self.marker in p else 0.0 for p in passages]


class ConstantReranker:
    name, model_id = "simulated", "simulated-constant"

    def score(self, query, passages):
        return [0.5] * len(passages)


class ScriptedReranker:
    name, model_id = "simulated", "simulated-scripted"

    def __init__(self, scores): self.scores, self.calls = list(scores), 0

    def score(self, query, passages):
        self.calls += 1
        return self.scores[: len(passages)]


class SlowReranker(ConstantReranker):
    def __init__(self, seconds: float) -> None: self.seconds = seconds

    def score(self, query, passages):
        time.sleep(self.seconds)
        return super().score(query, passages)


class BrokenReranker:
    name, model_id = "simulated", "simulated-broken"

    def __init__(self, result=None, exc: Exception | None = None) -> None: self.result, self.exc = result, exc

    def score(self, query, passages):
        if self.exc:
            raise self.exc
        return self.result(len(passages)) if callable(self.result) else self.result
