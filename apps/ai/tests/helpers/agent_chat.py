"""Purpose-routed scripted model for agentic-flow tests.

One instance can serve utility calls and generation. The purpose is
read from the system prompt, so scripts stay independent of ordering
between purposes. Items per purpose are consumed in order:
  str        -> streamed as one text part, then LLMDone(50, 10)
  callable   -> called with the request, must return str
  Exception  -> raised
  tuple      -> yielded verbatim (for hostile streams)
"""

import json
import types

from evalrag_ai.providers.llm import LLMDone


def purpose_of(request):
    head = request.system.lstrip()[:30]

    if head.startswith("You route"):
        return "classify"

    if head.startswith("You rewrite"):
        return "rewrite"

    if head.startswith("You judge"):
        return "grade"

    if head.startswith("You check"):
        return "verify"

    return "generate"


def label(value):
    return json.dumps({"label": value})


def rewrite(standalone, *variants):
    return json.dumps(
        {"standalone": standalone, "variants": list(variants)}
    )


def grades(*flags):
    def make(request):
        passages = json.loads(request.user)["passages"]

        return json.dumps({"grades": [
            {"n": p["n"], "relevant": bool(flags[i % len(flags)])}
            for i, p in enumerate(passages)
        ]})

    return make


def grade_first(count_relevant):
    """Mark the first `count_relevant` passages relevant."""

    def make(request):
        passages = json.loads(request.user)["passages"]

        return json.dumps({"grades": [
            {"n": p["n"], "relevant": i < count_relevant}
            for i, p in enumerate(passages)
        ]})

    return make


def verdicts(*labels):
    """Verifier reply: one label per unit (last label repeats)."""

    def make(request):
        units = json.loads(request.user)["units"]

        return json.dumps({"units": [
            {"id": u["id"], "verdict": labels[min(i, len(labels) - 1)]}
            for i, u in enumerate(units)
        ]})

    return make


class RoutedChat:
    provider = "scripted"
    model = "scripted-v1"

    def __init__(self, *, on_call=None, **scripts):
        self.scripts = {
            name: list(items) for name, items in scripts.items()
        }
        self.on_call = on_call
        self.calls = []  # (purpose, request)
        self.closed = 0

    def purposes(self):
        return [purpose for purpose, _ in self.calls]

    def requests_for(self, purpose):
        return [r for p, r in self.calls if p == purpose]

    def stream(self, request):
        purpose = purpose_of(request)
        self.calls.append((purpose, request))

        if self.on_call is not None:
            self.on_call(purpose, request)

        try:
            queue = self.scripts.get(purpose, [])

            if not queue:
                raise AssertionError(f"unscripted {purpose} call")

            item = queue.pop(0)

            if callable(item):
                item = item(request)

            if isinstance(item, Exception):
                raise item

            if isinstance(item, (tuple, types.GeneratorType)):
                yield from item
                return

            yield item
            yield LLMDone(50, 10, "stop")
        finally:
            self.closed += 1
