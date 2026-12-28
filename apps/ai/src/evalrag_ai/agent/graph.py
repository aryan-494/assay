"""Optional LangGraph orchestration of the existing answer nodes."""

from contextlib import closing
from dataclasses import dataclass, field
from threading import Event
from typing import TypedDict

from evalrag_ai.agent.errors import AnswerError, AnswerFailed
from evalrag_ai.agent.types import AnswerEvent, AnswerResult


class _GraphState(TypedDict):
    run: object


@dataclass(slots=True)
class _Delivery:
    event: AnswerEvent
    acknowledged: Event = field(default_factory=Event)


class _GraphStopped(Exception):
    """Internal cooperative cancellation signal."""


def _build_graph(agentic=False):
    try:
        from langgraph.config import get_stream_writer
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        raise AnswerError(
            "LangGraph is not installed. "
            "Install the optional agent dependency."
        ) from None

    def emit(state, method):
        run = state["run"]

        if run.cancel_requested.is_set():
            raise _GraphStopped()

        writer = get_stream_writer()

        with closing(getattr(run, method)()) as events:
            for event in events:
                if run.cancel_requested.is_set():
                    raise _GraphStopped()

                delivery = _Delivery(event)
                writer(delivery)

                # Wait until the consumer requests the next event.
                while not delivery.acknowledged.wait(0.05):
                    if run.cancel_requested.is_set():
                        raise _GraphStopped()

                if run.cancel_requested.is_set():
                    raise _GraphStopped()

        return {}

    def retrieve(state):
        return emit(state, "retrieve")

    def generate(state):
        return emit(state, "generate")

    def finalize(state):
        return emit(state, "finalize")

    def route(state):
        if state["run"].ready_to_generate:
            return "generate"

        return "finalize"

    if agentic:
        return _build_agentic(
            StateGraph, START, END, emit
        )

    builder = StateGraph(_GraphState)

    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "retrieve")

    builder.add_conditional_edges(
        "retrieve",
        route,
        {
            "generate": "generate",
            "finalize": "finalize",
        },
    )

    builder.add_edge("generate", "finalize")
    builder.add_edge("finalize", END)

    # Ephemeral graph: no checkpoint or external graph state.
    return builder.compile()


def _build_agentic(StateGraph, START, END, emit):
    """Same nodes as AgenticRun.drive(); edges come from flow.py."""

    from evalrag_ai.agent.flow import START as FIRST

    builder = StateGraph(_GraphState)

    for name in (
        "classify", "rewrite", "retrieve",
        "grade", "generate", "verify", "finalize",
    ):
        builder.add_node(
            name, lambda state, _n=name: emit(state, _n)
        )

    builder.add_edge(START, FIRST)

    def router(node):
        # The run owns the single transition table (flow.next_node).
        return lambda state: state["run"].route(node)

    targets = {
        "classify": ("rewrite", "finalize"),
        "rewrite": ("retrieve", "finalize"),
        "retrieve": ("grade", "rewrite", "generate", "finalize"),
        "grade": ("rewrite", "generate", "finalize"),
        # With verification off, route("generate") is always
        # "finalize", which is the Day 11 edge.
        "generate": ("verify", "finalize"),
        "verify": ("generate", "finalize"),
    }

    for node, options in targets.items():
        builder.add_conditional_edges(
            node, router(node), {o: o for o in options}
        )

    builder.add_edge("finalize", END)

    return builder.compile()


def stream_graph(pipeline, workspace_id, question, **kwargs):
    """Stream the same events as AnswerPipeline.stream()."""

    # Check the optional dependency before creating a database run.
    graph = _build_graph(
        agentic=getattr(pipeline, "agentic", None) is not None
    )

    try:
        from langsmith import tracing_context
    except ImportError:
        raise AnswerError(
            "The optional graph dependencies are incomplete."
        ) from None

    with tracing_context(enabled=False):
        with closing(_stream_graph(
            graph, pipeline, workspace_id, question, **kwargs
        )) as events:
            yield from events


def _stream_graph(graph, pipeline, workspace_id, question, **kwargs):
    run = pipeline.new_run(
        workspace_id, question, **kwargs
    )

    iterator = None
    pending = None
    terminal = False

    def stop(code):
        nonlocal iterator, pending

        run.cancel_requested.set()

        if pending is not None:
            pending.acknowledged.set()
            pending = None

        if iterator is not None:
            try:
                iterator.close()
            except Exception:
                # The graph may report cooperative cancellation.
                pass
            finally:
                iterator = None

        # Finalize cancellation only after stopping graph execution.
        if not run.closed:
            run.abort(code)

    try:
        iterator = graph.stream(
            {"run": run},
            stream_mode="custom",
            config={"recursion_limit": 60},
        )

        for delivery in iterator:
            if not isinstance(delivery, _Delivery):
                raise RuntimeError("Invalid graph event.")

            if terminal:
                raise RuntimeError("Event after graph completion.")

            pending = delivery
            event = delivery.event

            if event.kind in ("final", "error"):
                terminal = True

            yield event

            delivery.acknowledged.set()
            pending = None

        if not terminal:
            raise RuntimeError("Missing graph terminal event.")

    except (GeneratorExit, KeyboardInterrupt):
        stop("cancelled")
        raise

    except Exception:
        stop("internal_error")

        if not terminal:
            yield AnswerEvent(
                "error",
                run.run_id,
                code="internal_error",
                message="The graph run could not be completed.",
            )

    finally:
        if iterator is not None or not run.closed:
            stop("cancelled")


def answer_graph(
    pipeline, workspace_id, question, **kwargs
) -> AnswerResult:
    """Consume the graph stream and return its authoritative result."""

    with closing(stream_graph(
        pipeline, workspace_id, question, **kwargs
    )) as events:
        for event in events:
            if event.kind == "error":
                raise AnswerFailed(
                    event.code or "internal_error",
                    event.message or "The graph answer failed.",
                )

            if event.kind == "final" and event.result is not None:
                return event.result

    raise AnswerFailed(
        "internal_error",
        "No final graph answer was produced.",
    )
