from __future__ import annotations

import io
import zipfile

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from evalrag_ai.ingestion.errors import ParseError
from evalrag_ai.ingestion.normalize import normalize_text
from evalrag_ai.ingestion.parsers import ParsedDocument, ParseLimits

_MAX_UNCOMPRESSED = 200 * 1024 * 1024  # zip-bomb guard


def parse_docx(data: bytes, limits: ParseLimits) -> ParsedDocument:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if sum(i.file_size for i in zf.infolist()) > _MAX_UNCOMPRESSED:
                raise ParseError("The DOCX expands to an unreasonable size.")
        document = Document(io.BytesIO(data))
        blocks: list[str] = []
        for child in document.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                blocks.append(Paragraph(child, document).text)
            elif tag == "tbl":
                for row in Table(child, document).rows:
                    cells = [c.text.strip() for c in row.cells]
                    blocks.append(" | ".join(cells))
    except ParseError:
        raise
    except Exception:
        raise ParseError("The DOCX could not be read (it may be corrupted or not a Word document).") from None
    return ParsedDocument(text=normalize_text("\n".join(blocks)))
