"""The single transition table for the agentic answer flow.

Both the plain driver and the LangGraph driver call `next_node`, so the
routing cannot diverge. This module is pure: no I/O, no clocks.
"""

from __future__ import annotations

from dataclasses import dataclass


START = "classify"
TERMINAL = frozenset({"generate", "finalize"})


@dataclass(frozen=True, slots=True)
class FlowState:
    failed: bool = False
    route: str | None = None  # in_scope | chitchat | unsafe
    pending_grade: int = 0  # ungraded candidates after retrieval
    relevant: int = 0
    min_relevant: int = 1
    can_retry: bool = False


def _after_evidence(state: FlowState) -> str:
    # Blueprint section 7.6: enough -> generate; too few and a retry is
    # affordable -> rewrite; otherwise stop. With some (but fewer than
    # min_relevant) relevant passages and no retry left, we generate
    # from what was found: the model may still answer or emit the
    # insufficient-context sentinel. With none, finalize refuses.
    if state.relevant >= state.min_relevant:
        return "generate"

    if state.can_retry:
        return "rewrite"

    if state.relevant > 0:
        return "generate"

    return "finalize"


def next_node(node: str, state: FlowState) -> str:
    if state.failed:
        return "finalize"

    if node == "classify":
        return "rewrite" if state.route == "in_scope" else "finalize"

    if node == "rewrite":
        return "retrieve"

    if node == "retrieve":
        if state.pending_grade > 0:
            return "grade"

        return _after_evidence(state)

    if node == "grade":
        return _after_evidence(state)

    raise ValueError("Unknown flow node.")
