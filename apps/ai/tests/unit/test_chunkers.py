import random

import pytest

from evalrag_ai.ingestion.chunkers import chunk_text


def check(text: str, size: int, overlap: int):
    chunks = chunk_text(text, size, overlap)
    for i, c in enumerate(chunks):
        assert c.ordinal == i
        assert c.text == text[c.start : c.end]  # THE invariant
        assert 0 < len(c.text) <= size
        assert c.text == c.text.strip()
    for a, b in zip(chunks, chunks[1:]):
        assert b.start > a.start and b.end > a.end  # strictly advancing, none contained in another
        assert a.end - b.start <= overlap  # overlap bound (negative means a gap of trimmed whitespace)
    # no non-whitespace character is lost
    covered = bytearray(len(text))
    for c in chunks:
        covered[c.start : c.end] = b"\x01" * (c.end - c.start)
    lost = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert lost == [], f"lost characters at {lost[:5]}"
    return chunks


def test_empty_text_gives_no_chunks():
    assert chunk_text("", 100, 10) == []


def test_short_document_is_one_chunk():
    chunks = check("Just a short note.", 512, 64)
    assert len(chunks) == 1 and (chunks[0].start, chunks[0].end) == (0, 18)


def test_exact_boundary_sizes():
    text = "x" * 100
    assert len(check(text, 100, 10)) == 1
    two = check("x" * 101, 100, 10)
    assert len(two) == 2 and two[0].end == 100 and two[-1].end == 101


def test_hard_split_without_separators_respects_overlap_zero():
    chunks = check("y" * 250, 100, 0)
    assert [(c.start, c.end) for c in chunks] == [(0, 100), (100, 200), (200, 250)]


def test_overlap_is_present_and_bounded():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = check(text, 80, 30)
    assert len(chunks) > 3
    assert any(a.end > b.start for a, b in zip(chunks, chunks[1:]))  # some real overlap
    no_overlap = check(text, 80, 0)
    assert all(a.end <= b.start for a, b in zip(no_overlap, no_overlap[1:]))


def test_prefers_paragraph_boundaries():
    para = ("A sentence that is reasonably long. " * 4).strip()
    text = "\n\n".join([para] * 5)
    chunks = check(text, 400, 0)
    for c in chunks[1:]:
        assert text[c.start - 2 : c.start] == "\n\n"  # chunks begin right after a paragraph break


def test_unicode_offsets_are_code_points():
    text = "héllo 😀 wörld. " * 40
    chunks = check(text.strip(), 64, 8)
    assert chunks and all(c.text == text.strip()[c.start : c.end] for c in chunks)


def test_validation():
    with pytest.raises(ValueError):
        chunk_text("abc", 10, 10)
    with pytest.raises(ValueError):
        chunk_text("abc", 0, 0)
    with pytest.raises(ValueError):
        chunk_text("abc", 10, -1)


def test_random_text_properties():
    rng = random.Random(1234)
    words = ["alpha", "be", "gamma-delta", "epsilon.", "z", "ünï", "😀", "a" * 30, "\n", "\n\n", "x" * 90]
    for _ in range(400):
        text = "".join(rng.choice(words) + rng.choice([" ", " ", "", "\n"]) for _ in range(rng.randint(1, 120))).strip()
        size = rng.choice([64, 80, 100, 256])
        overlap = rng.choice([0, 1, size // 8, size // 2, size - 1])
        check(text, size, overlap)
