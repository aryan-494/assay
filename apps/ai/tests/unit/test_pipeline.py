import hashlib

import pytest
from helpers.files import make_pdf

from evalrag_ai.ingestion.errors import RecipeError
from evalrag_ai.ingestion.parsers import MIME_PDF, MIME_TXT
from evalrag_ai.ingestion.pipeline import process_document


def test_chunk_offsets_match_normalized_text_and_hash():
    body = " ".join(f"Sentence number {i} talks about retrieval." for i in range(120))
    out = process_document(body.encode(), MIME_TXT, chunk_strategy="recursive", chunk_size=200, chunk_overlap=40)
    assert len(out.chunks) > 5
    for c in out.chunks:
        assert c.text == out.parsed.text[c.start : c.end]
        assert c.sha256 == hashlib.sha256(c.text.encode()).digest()
        assert c.token_count >= 1 and c.page_start is None


def test_pdf_chunks_carry_page_ranges():
    pages = [[f"Page {n} sentence {i}." for i in range(1, 12)] for n in (1, 2, 3)]
    out = process_document(make_pdf(pages), MIME_PDF, chunk_strategy="recursive", chunk_size=150, chunk_overlap=20)
    assert out.parsed.page_count == 3
    first, last = out.chunks[0], out.chunks[-1]
    assert (first.page_start, last.page_end) == (1, 3)
    assert all(c.page_start <= c.page_end for c in out.chunks)
    for c in out.chunks:
        assert c.text == out.parsed.text[c.start : c.end]
        for span in out.parsed.pages:  # page numbers agree with the page spans
            if span.start <= c.start < span.end:
                assert c.page_start == span.page


def test_unsupported_strategy():
    with pytest.raises(RecipeError, match="token"):
        process_document(b"hello", MIME_TXT, chunk_strategy="token", chunk_size=100, chunk_overlap=10)
