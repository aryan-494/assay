from __future__ import annotations

from evalrag_ai.ingestion.errors import ParseError
from evalrag_ai.ingestion.normalize import normalize_text
from evalrag_ai.ingestion.parsers import ParsedDocument, ParseLimits


def parse_text(data: bytes, limits: ParseLimits) -> ParsedDocument:
    """TXT and Markdown. Markdown syntax is kept as written: it is part of the text the user wrote."""
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ParseError("The text file is not valid UTF-8.") from None
    return ParsedDocument(text=normalize_text(raw))
