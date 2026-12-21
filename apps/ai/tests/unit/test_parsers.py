import io
import zipfile

import pytest
from helpers.files import make_docx, make_pdf

from evalrag_ai.ingestion.errors import ParseError
from evalrag_ai.ingestion.parsers import MIME_DOCX, MIME_MD, MIME_PDF, MIME_TXT, ParseLimits, parse_document


def test_pdf_text_pages_and_spans():
    data = make_pdf([["Quarterly revenue grew twelve percent.", "Margins improved."], [], ["Appendix: methodology notes."]])
    doc = parse_document(data, MIME_PDF)
    assert doc.page_count == 3
    assert "Quarterly revenue grew twelve percent." in doc.text and "Appendix: methodology notes." in doc.text
    assert [p.page for p in doc.pages] == [1, 3]  # the textless page is skipped but still counted
    for span in doc.pages:  # spans index into the exact normalized text
        assert doc.text[span.start : span.end].strip()
    assert "Appendix" in doc.text[doc.pages[1].start : doc.pages[1].end]
    assert doc.text == doc.text.strip() and "\n\n\n" not in doc.text


def test_pdf_malformed_truncated_and_garbage():
    good = make_pdf([["hello world"]])
    for bad in (good[: len(good) // 2], b"%PDF-1.4\nthis is not a pdf at all", b"\x00\x01\x02" * 50):
        with pytest.raises(ParseError, match="could not be read"):
            parse_document(bad, MIME_PDF)


def test_pdf_without_text_layer():
    with pytest.raises(ParseError, match="No extractable text"):
        parse_document(make_pdf([[], []]), MIME_PDF)


def test_pdf_page_limit_and_timeout():
    data = make_pdf([["a page"]] * 4)
    with pytest.raises(ParseError, match="limit is 3"):
        parse_document(data, MIME_PDF, ParseLimits(max_pages=3))
    with pytest.raises(ParseError, match="took longer"):
        parse_document(data, MIME_PDF, ParseLimits(timeout_seconds=1e-9))


def test_docx_paragraphs_and_tables_in_order():
    data = make_docx(["Title line", "Body paragraph one."], table=[["Name", "Score"], ["Ada", "10"]])
    doc = parse_document(data, MIME_DOCX)
    assert doc.text.index("Title line") < doc.text.index("Body paragraph one.") < doc.text.index("Name | Score")
    assert "Ada | 10" in doc.text


def test_docx_malformed():
    for bad in (b"PK\x03\x04 not really", b"just text", make_docx(["x"])[:200]):
        with pytest.raises(ParseError, match="DOCX could not be read"):
            parse_document(bad, MIME_DOCX)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:  # a valid zip that is not a Word document
        zf.writestr("hello.txt", "hi")
    with pytest.raises(ParseError):
        parse_document(buf.getvalue(), MIME_DOCX)


def test_text_and_markdown():
    md = b"\xef\xbb\xbf# Title\r\n\r\nSome *markdown*  text.\r\n"
    for mime in (MIME_MD, MIME_TXT):
        assert parse_document(md, mime).text == "# Title\n\nSome *markdown* text."


def test_text_invalid_utf8_and_empty():
    with pytest.raises(ParseError, match="UTF-8"):
        parse_document(b"\xff\xfe\x00bad", MIME_TXT)
    with pytest.raises(ParseError, match="empty"):
        parse_document(b"", MIME_TXT)
    with pytest.raises(ParseError, match="No extractable text"):
        parse_document(b" \n\t \n", MIME_TXT)


def test_unsupported_type_and_size_cap():
    with pytest.raises(ParseError, match="Unsupported file type"):
        parse_document(b"data", "application/zip")
    with pytest.raises(ParseError, match="too large"):
        parse_document(b"word " * 1000, MIME_TXT, ParseLimits(max_chars=1000))
