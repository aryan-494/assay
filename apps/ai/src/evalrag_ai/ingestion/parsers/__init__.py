"""Parsers turn raw bytes into normalized text plus page spans."""
from __future__ import annotations

from dataclasses import dataclass

from evalrag_ai.ingestion.errors import ParseError


@dataclass(frozen=True, slots=True)
class PageSpan:
    page: int  # 1-based
    start: int  # offsets into ParsedDocument.text
    end: int


@dataclass(frozen=True, slots=True)
class ParseLimits:
    max_pages: int = 500
    timeout_seconds: float = 60.0
    max_chars: int = 5_000_000


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    text: str  # already normalized; all offsets refer to this exact string
    pages: tuple[PageSpan, ...] = ()
    page_count: int | None = None


MIME_PDF = "application/pdf"
MIME_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MIME_MD = "text/markdown"
MIME_TXT = "text/plain"
SUPPORTED_MIMES = (MIME_PDF, MIME_DOCX, MIME_MD, MIME_TXT)


def parse_document(data: bytes, mime_type: str, limits: ParseLimits | None = None) -> ParsedDocument:
    from evalrag_ai.ingestion.parsers import docx, pdf, text

    limits = limits or ParseLimits()
    if not data:
        raise ParseError("The file is empty.")
    if mime_type == MIME_PDF:
        parsed = pdf.parse_pdf(data, limits)
    elif mime_type == MIME_DOCX:
        parsed = docx.parse_docx(data, limits)
    elif mime_type in (MIME_MD, MIME_TXT):
        parsed = text.parse_text(data, limits)
    else:
        raise ParseError(f"Unsupported file type: {mime_type!r}.")
    if not parsed.text.strip():
        raise ParseError("No extractable text was found (a scanned or image-only file needs OCR, which is not supported).")
    if len(parsed.text) > limits.max_chars:
        raise ParseError(f"The extracted text is too large to index (limit {limits.max_chars:,} characters).")
    return parsed
