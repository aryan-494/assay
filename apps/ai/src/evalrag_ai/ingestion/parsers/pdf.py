from __future__ import annotations

import io
import time

from pypdf import PdfReader

from evalrag_ai.ingestion.errors import ParseError
from evalrag_ai.ingestion.normalize import normalize_text
from evalrag_ai.ingestion.parsers import PageSpan, ParsedDocument, ParseLimits

PAGE_SEPARATOR = "\n\n"


def parse_pdf(data: bytes, limits: ParseLimits) -> ParsedDocument:
    deadline = time.monotonic() + limits.timeout_seconds
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("The PDF is password-protected.")
        page_count = len(reader.pages)
        if page_count > limits.max_pages:
            raise ParseError(f"The PDF has {page_count} pages; the limit is {limits.max_pages}.")
        parts: list[tuple[int, str]] = []
        for number, page in enumerate(reader.pages, start=1):
            if time.monotonic() > deadline:
                raise ParseError(f"Parsing the PDF took longer than {limits.timeout_seconds:g} seconds.")
            page_text = normalize_text(page.extract_text() or "")
            if page_text:
                parts.append((number, page_text))
    except ParseError:
        raise
    except Exception:  # pypdf raises many types for damaged files; the message could echo file content, so it is dropped
        raise ParseError("The PDF could not be read (it may be corrupted or malformed).") from None

    # Pages are joined with exactly one blank line, so the joined string is already normalized and the
    # per-page offsets stay valid. Pages without text are skipped (they still count in page_count).
    spans: list[PageSpan] = []
    pieces: list[str] = []
    cursor = 0
    for number, page_text in parts:
        if pieces:
            cursor += len(PAGE_SEPARATOR)
        spans.append(PageSpan(page=number, start=cursor, end=cursor + len(page_text)))
        pieces.append(page_text)
        cursor += len(page_text)
    return ParsedDocument(text=PAGE_SEPARATOR.join(pieces), pages=tuple(spans), page_count=page_count)
