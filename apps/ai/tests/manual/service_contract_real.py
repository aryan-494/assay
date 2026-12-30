"""Check the wire adapter against the actual Day 12 pipeline types and limits.

No database, model requests, or LangGraph are required.
"""

import json
import unittest
from dataclasses import replace
from uuid import uuid4

from evalrag_ai.agent.agentic import CHITCHAT
from evalrag_ai.agent.agentic_limits import (
    MAX_HISTORY_CHARS, MAX_HISTORY_TURNS, validate_history,
)
from evalrag_ai.agent.citations import MAX_GENERATED_CHARS, SNIPPET_CHARS
from evalrag_ai.agent.context import validate_question
from evalrag_ai.agent.limits import MAX_GENERATION_TOP_K, MAX_QUESTION_CHARS
from evalrag_ai.agent.types import (
    AgentStats, AnswerEvent, AnswerResult, AnswerStats, Citation,
)
from evalrag_ai.service import request
from evalrag_ai.service.events import (
    StreamProtocolError, VerifiedEventEncoder, final_payload,
)


class PipelineContractTests(unittest.TestCase):
    def test_wire_limits_match_pipeline(self):
        self.assertEqual(request.MAX_QUESTION_CHARS, MAX_QUESTION_CHARS)
        self.assertEqual(request.MAX_TOP_K, MAX_GENERATION_TOP_K)
        self.assertEqual(request.MAX_HISTORY_TURNS, MAX_HISTORY_TURNS)
        self.assertEqual(request.MAX_HISTORY_CHARS, MAX_HISTORY_CHARS)

        data = {
            "question": "What does the policy cover? 🚀",
            "conversation": [{"role": "assistant", "content": "The policy."}],
            "index_config_id": str(uuid4()),
            "pipeline_config": {"top_k": MAX_GENERATION_TOP_K},
        }
        parsed = request.parse_query(json.dumps(data).encode("utf-8"))
        self.assertEqual(validate_question(parsed.question), parsed.question)
        self.assertEqual(validate_history(parsed.history()), tuple(parsed.history()))

    def test_actual_result_and_event_types(self):
        rid = uuid4()
        citation = Citation(
            ordinal=1, chunk_id=uuid4(), document_id=uuid4(), filename="policy.pdf",
            page_start=1, page_end=1, char_start=0, char_end=7,
            snippet="x" * SNIPPET_CHARS, score=0.9,
        )
        result = AnswerResult(
            run_id=rid,
            answer="Covered [1].",
            citations=(citation,),
            refused=False, refusal_reason=None,
            truncated=False, invalid_markers=(), malformed_markers=0,
            stats=AnswerStats(run_recorded=True, total_ms=2.5),
            route="in_scope", agent=AgentStats(generations=1, verifications=1),
            grounded=True,
        )
        encoder = VerifiedEventEncoder(rid)
        encoder.start()
        for node in ("classify", "rewrite", "retrieve", "grade", "evidence",
                     "generate", "verify", "generate", "verify", "finalize"):
            encoder.accept(AnswerEvent("step", rid, node=node, status="start"))
            encoder.accept(AnswerEvent("step", rid, node=node, status="end", elapsed_ms=1))
        frame = encoder.accept(AnswerEvent("final", rid, result=result)).decode()
        payload = json.loads(frame.split("\n")[2][6:])
        self.assertEqual(payload["answer"], result.answer)
        self.assertEqual(payload["citations"][0]["filename"], citation.filename)
        self.assertTrue(encoder.terminal)

        # Real maximum answer length, and a source snippet at its exact cap.
        maximum = replace(result, answer="a" * (MAX_GENERATED_CHARS - 3) + "[1]")
        self.assertEqual(len(final_payload(maximum, rid)["answer"]), MAX_GENERATED_CHARS)
        with self.assertRaises(StreamProtocolError):
            final_payload(replace(maximum, answer=maximum.answer + "a"), rid)

    def test_actual_chitchat_and_refusal_types(self):
        rid = uuid4()
        canned = AnswerResult(
            run_id=rid, answer=CHITCHAT, citations=(),
            refused=False, refusal_reason=None, truncated=False,
            invalid_markers=(), malformed_markers=0,
            stats=AnswerStats(run_recorded=True), route="chitchat",
            agent=AgentStats(), grounded=None,
        )
        self.assertEqual(final_payload(canned, rid)["answer"], CHITCHAT)
        refused = replace(
            canned, answer="No supported answer.", refused=True,
            refusal_reason="ungrounded", route="in_scope", grounded=False,
            agent=AgentStats(generations=2, verifications=2, regenerations=1),
            regenerations=1,
        )
        payload = final_payload(refused, rid)
        self.assertTrue(payload["refused"])
        self.assertFalse(payload["grounded"])
        self.assertEqual(payload["regenerations"], 1)


if __name__ == "__main__":
    unittest.main()
