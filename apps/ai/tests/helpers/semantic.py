"""TEST DOUBLE that imitates two well-known properties of dense embedding models, so hybrid retrieval can be tested offline:
  1. synonyms and paraphrases land close together (SYNONYMS maps them to one canonical word);
  2. exact identifiers such as 'E-4417' carry almost no signal (any token containing a digit is dropped).
It is NOT a real model. It shows that the fusion logic combines two complementary signals; it proves nothing about Gemini."""
from __future__ import annotations

import re

from evalrag_ai.providers.embeddings import EMBEDDING_DIM, HashingEmbeddings

SYNONYMS = {
    "money": "refund", "reimbursement": "refund", "reimburse": "refund", "returned": "refund", "return": "refund", "bought": "purchase",
    "staff": "employee", "authenticate": "log", "corporate": "company", "timed": "time", "deliver": "ship", "delivery": "ship", "workers": "employee", "access": "log", "internal": "company",
}


class ConceptEmbeddings(HashingEmbeddings):
    name = "concept"

    def __init__(self, model: str, dimensions: int = EMBEDDING_DIM) -> None:
        super().__init__(model, dimensions)

    @staticmethod
    def _normalise(text: str) -> str:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return " ".join(SYNONYMS.get(w, w) for w in words if not any(ch.isdigit() for ch in w))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([self._normalise(t) for t in texts])
