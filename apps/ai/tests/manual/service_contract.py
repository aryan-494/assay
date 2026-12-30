"""Dependency-light wire checks. HTTP and real pipeline tests follow separately."""
import json
import unittest
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

from evalrag_ai.service.events import (
    KEEP_ALIVE, StreamProtocolError, VerifiedEventEncoder, final_payload,
)
from evalrag_ai.service.request import InvalidRequest, MAX_BODY_BYTES, parse_query


def body(value):
    return json.dumps(value, ensure_ascii=False).encode()


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.recipe = UUID("aabbccdd-1122-4333-8444-aabbccddeeff")
        self.data = {
            "question": "Refund कब मिलेगा? 🚀",
            "conversation": [{"role": "user", "content": "Order 42"}],
            "index_config_id": str(self.recipe),
            "pipeline_config": {"top_k": 3},
        }

    def rejected(self, raw):
        with self.assertRaises(InvalidRequest) as error:
            parse_query(raw)
        self.assertEqual(str(error.exception), "")

    def test_valid_and_repr(self):
        request = parse_query(body(self.data))
        self.assertEqual(request.question, self.data["question"])
        self.assertEqual(request.history(), self.data["conversation"])
        self.assertEqual(request.index_config_id, self.recipe)
        self.assertEqual(request.top_k, 3)
        self.assertNotIn("Refund", repr(request))
        self.assertNotIn("Order 42", repr(request.conversation[0]))

    def test_newline_normalization(self):
        raw = self.data | {"question": "  line1\r\nline2\r  "}
        self.assertEqual(parse_query(body(raw)).question, "line1\nline2")

    def test_body_limit_and_encoding(self):
        for raw in [b"", b"x" * (MAX_BODY_BYTES + 1), b"\xff", b"null", b"[1]", b"{}",
                    b"[" * 2000 + b"]" * 2000]:
            with self.subTest(size=len(raw)):
                self.rejected(raw)

    def test_duplicate_keys(self):
        raw = body(self.data)
        self.rejected(raw.replace(b'"top_k": 3', b'"top_k": 3, "top_k": 4'))
        self.rejected(raw.replace(b'"role": "user"', b'"role": "user", "role": "assistant"'))
        self.rejected(raw[:-1] + b', "question": "duplicate"}')

    def test_required_fields(self):
        for key in self.data:
            self.rejected(body({k: v for k, v in self.data.items() if k != key}))

    def test_no_identity_or_model_overrides(self):
        for key in ("wid", "uid", "rid", "workspace_id", "user_id", "request_id"):
            self.rejected(body(self.data | {key: str(uuid4())}))
        for key in ("verify", "model", "temperature", "retrieval_mode", "max_llm_calls"):
            self.rejected(body(self.data | {"pipeline_config": {"top_k": 3, key: False}}))

    def test_top_k_is_strict(self):
        for value in [0, 21, "3", 3.0, True, None, float("nan"), float("inf")]:
            self.rejected(body(self.data | {"pipeline_config": {"top_k": value}}))
        for value in (1, 20):
            self.assertEqual(parse_query(body(self.data | {"pipeline_config": {"top_k": value}})).top_k, value)

    def test_recipe_uuid(self):
        for value in [None, self.recipe.hex, "00000000-0000-0000-0000-000000000000",
                      "not UUID", str(self.recipe).upper()]:
            self.rejected(body(self.data | {"index_config_id": value}))

    def test_question_limits_and_controls(self):
        for question in ["", "  ", "a"*8001, "\x00question", "A\x7f", "A\u202eB", "A\u2028B"]:
            self.rejected(body(self.data | {"question": question}))
        raw = json.dumps(self.data | {"question": "\ud800"}).encode()
        self.rejected(raw)
        self.assertEqual(len(parse_query(body(self.data | {"question": "a"*8000})).question), 8000)

    def test_history_rules(self):
        turn = self.data["conversation"][0]
        values = [None, [turn]*7, [{"role": "system", "content": "Q"}],
                  [{"role": [], "content": "Q"}],
                  [turn | {"extra": True}], [turn | {"content": "a"*1001}],
                  [turn | {"content": ""}], [turn | {"content": "\u200d"}]]
        for value in values:
            self.rejected(body(self.data | {"conversation": value}))
        self.assertEqual(len(parse_query(body(self.data | {"conversation": [turn]*6})).conversation), 6)
        self.assertEqual(parse_query(body(self.data | {"conversation": []})).history(), [])


def event(run, kind, **kwargs):
    return NS(run_id=run, kind=kind, **kwargs)


def read_frame(raw):
    lines = raw.decode().split("\n")
    assert lines[-2:] == ["", ""]
    assert len(lines) == 5
    return int(lines[0][4:]), lines[1][7:], json.loads(lines[2][6:])


class EventTests(unittest.TestCase):
    def setUp(self):
        self.run = uuid4()
        self.citation = NS(ordinal=1, chunk_id=uuid4(), document_id=uuid4(),
                           filename="refunds.txt", page_start=None, page_end=None,
                           snippet="Refunds within 30 days.", score=0.9)
        self.result = NS(run_id=self.run, stats=NS(run_recorded=True, total_ms=120.25),
                         refused=False, truncated=False, grounded=True,
                         route="in_scope", regenerations=0,
                         answer="Refunds within 30 days [1].",
                         citations=(self.citation,), refusal_reason=None,
                         invalid_markers=(), malformed_markers=0, agent=NS(generations=1))

    def encoder(self):
        enc = VerifiedEventEncoder(self.run)
        self.assertEqual(read_frame(enc.start()), (1, "run.started", {
            "runId": str(self.run), "cache": "none",
        }))
        return enc

    def step(self, enc, node):
        start = enc.accept(event(self.run, "step", node=node, status="start"))
        end = enc.accept(event(self.run, "step", node=node, status="end",
                               elapsed_ms=1.5, data={"secret": "private text"}))
        self.assertNotIn(b"private text", end)
        return read_frame(start), read_frame(end)

    def finalized(self):
        enc = self.encoder()
        self.step(enc, "finalize")
        return enc

    def test_happy_path(self):
        enc = self.encoder()
        for node in ("classify", "rewrite", "retrieve", "grade", "evidence", "generate", "verify"):
            self.step(enc, node)
        self.step(enc, "finalize")
        sequence, name, data = read_frame(enc.accept(event(self.run, "final", result=self.result)))
        self.assertEqual((sequence, name), (18, "final"))
        self.assertTrue(data["grounded"])
        self.assertEqual(data["latencyMs"], 120)
        self.assertEqual(data["citations"][0]["chunkId"], str(self.citation.chunk_id))
        self.assertTrue(enc.terminal)
        with self.assertRaises(StreamProtocolError):
            enc.accept(event(self.run, "final", result=self.result))

    def test_frame_injection_and_unicode(self):
        self.result.answer = "Refunds 🚀\n\nevent: error\ndata: fake [1]."
        enc = self.finalized()
        raw = enc.accept(event(self.run, "final", result=self.result))
        self.assertEqual(read_frame(raw)[2]["answer"], self.result.answer)
        self.assertNotIn(b"\nevent: error", raw)
        self.assertEqual(KEEP_ALIVE, b": keep-alive\n\n")

    def test_no_provisional_tokens(self):
        enc = self.encoder()
        with self.assertRaises(StreamProtocolError):
            enc.accept(event(self.run, "token", text="UNVERIFIED DRAFT"))
        raw = enc.fail("llm_error")
        self.assertNotIn(b"UNVERIFIED", raw)

    def test_error_opaque_and_terminal(self):
        enc = self.encoder()
        raw = enc.accept(event(self.run, "error", code="secret text", message="private API key"))
        self.assertEqual(read_frame(raw)[2]["code"], "internal_error")
        self.assertNotIn(b"private", raw)
        self.assertTrue(enc.terminal)
        with self.assertRaises(StreamProtocolError):
            enc.fail("cancelled")

    def test_wrong_run(self):
        enc = self.encoder()
        with self.assertRaises(StreamProtocolError):
            enc.accept(event(uuid4(), "step", node="classify", status="start"))

    def test_step_order(self):
        enc = self.encoder()
        with self.assertRaises(StreamProtocolError):
            enc.accept(event(self.run, "step", node="classify", status="end", elapsed_ms=1))
        enc.accept(event(self.run, "step", node="classify", status="start"))
        with self.assertRaises(StreamProtocolError):
            enc.accept(event(self.run, "step", node="rewrite", status="start"))
        with self.assertRaises(StreamProtocolError):
            enc.accept(event(self.run, "final", result=self.result))

    def test_final_requires_persistence_and_grounding(self):
        for overrides in [dict(grounded=None), dict(grounded=False), dict(route=None),
                          dict(invalid_markers=(99,)), dict(malformed_markers=1)]:
            altered = NS(**(vars(self.result) | overrides))
            with self.assertRaises(StreamProtocolError):
                final_payload(altered, self.run)
        self.result.stats.run_recorded = False
        with self.assertRaises(StreamProtocolError):
            final_payload(self.result, self.run)

    def test_citations_match_markers(self):
        for answer in ["Refunds", "Refunds [2]", "Refunds [01]", "Refunds [1] [2]"]:
            with self.subTest(answer=answer):
                altered = NS(**(vars(self.result) | {"answer": answer}))
                with self.assertRaises(StreamProtocolError):
                    final_payload(altered, self.run)
        self.result.citations = (self.citation, self.citation)
        with self.assertRaises(StreamProtocolError):
            final_payload(self.result, self.run)

    def test_invalid_citation_metadata(self):
        self.citation.score = float("nan")
        with self.assertRaises(StreamProtocolError):
            final_payload(self.result, self.run)

    def test_refusal(self):
        for grounded, reason in [(False, "ungrounded"), (None, "no_evidence")]:
            result = NS(**(vars(self.result) | {"grounded": grounded, "refused": True,
                        "refusal_reason": reason, "answer": "I could not answer.", "citations": ()}))
            self.assertTrue(final_payload(result, self.run)["refused"])

    def test_chitchat_exception(self):
        result = NS(**(vars(self.result) | {"grounded": None, "route": "chitchat",
               "answer": "Hello! I answer questions using the documents in your workspace. Ask me something about them.",
               "citations": (), "agent": NS(generations=0)}))
        self.assertEqual(final_payload(result, self.run)["route"], "chitchat")
        result.answer = "Unverified generated claim."
        with self.assertRaises(StreamProtocolError):
            final_payload(result, self.run)

    def test_no_data_after_finalize(self):
        enc = self.finalized()
        with self.assertRaises(StreamProtocolError):
            enc.accept(event(self.run, "step", node="verify", status="start"))
