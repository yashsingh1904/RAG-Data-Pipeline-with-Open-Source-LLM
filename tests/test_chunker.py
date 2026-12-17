"""Offline unit tests for Markdown ingestion and structure/fixed chunking."""

from pathlib import Path

import pytest

from rag.ingest.chunker import (
    chunk_documents,
    load_chunks_jsonl,
    save_chunks_jsonl,
    split_markdown_sections,
    subsplit_text,
)
from rag.ingest.loader import compute_content_hash, extract_title, load_markdown_dir
from rag.schemas import Document


def test_load_markdown_dir_deterministic_nested_and_skips_empty(tmp_path: Path) -> None:
    """Verify recursive sorting, doc_id formatting, H1 extraction, and empty-file skipping."""
    (tmp_path / "z_last.md").write_bytes(b"No heading here.\r\nJust body.\r\n")
    (tmp_path / "dependencies").mkdir()
    (tmp_path / "dependencies" / "index.md").write_bytes(
        b"# Dependencies Guide\r\n\r\nUse DI cleanly.\r\n",
    )
    (tmp_path / "a_first.md").write_bytes(b"# First Doc\n\nAlpha content.\n")
    (tmp_path / "empty.md").write_bytes(b"   \n\t\r\n  ")

    docs = load_markdown_dir(tmp_path)
    assert [doc.doc_id for doc in docs] == ["a_first", "dependencies_index", "z_last"]

    dep_doc = docs[1]
    assert dep_doc.title == "Dependencies Guide"
    assert dep_doc.source_path == "dependencies/index.md"
    assert dep_doc.section_path == ["Dependencies Guide"]
    assert "\r\n" not in dep_doc.text
    assert dep_doc.content_hash == compute_content_hash("# Dependencies Guide\n\nUse DI cleanly.\n")

    fallback_doc = docs[2]
    assert fallback_doc.title == "z_last"
    assert fallback_doc.section_path == ["z_last"]


def test_load_markdown_dir_missing_raises(tmp_path: Path) -> None:
    """Verify load_markdown_dir raises FileNotFoundError for a nonexistent directory."""
    with pytest.raises(FileNotFoundError):
        load_markdown_dir(tmp_path / "does_not_exist")


def test_fenced_code_blocks_prevent_fake_headings() -> None:
    """Verify # comments inside backtick and tilde fences are ignored by title and section parsers."""
    markdown = (
        "```python\n"
        "# Fake title inside code\n"
        "x = 1\n"
        "```\n\n"
        "# Real Title\n\n"
        "Intro paragraph.\n\n"
        "~~~bash\n"
        "## Fake section inside tilde fence\n"
        "echo hi\n"
        "~~~\n"
    )
    assert extract_title(markdown, fallback="fallback") == "Real Title"

    sections = split_markdown_sections(markdown, default_section="Fallback")
    assert len(sections) == 2
    assert sections[0][0] == "Fallback"
    assert "# Fake title inside code" in sections[0][1]
    assert sections[1][0] == "Real Title"
    assert "## Fake section inside tilde fence" in sections[1][1]
    for _label, sec_text, start, end in sections:
        assert markdown[start:end] == sec_text


def test_structure_strategy_hierarchy_offsets_and_overlap() -> None:
    """Verify structure chunking tracks H1 > H2 > H3 hierarchy, offsets, and overlap."""
    long_lines = "\n".join(f"Line {idx:02d}: structured content block." for idx in range(25))
    markdown = (
        "Lead intro.\n\n"
        "# Guide\n\n"
        "Top level notes.\n\n"
        "## Setup\n\n"
        "### Python\n\n"
        f"{long_lines}\n\n"
        "## Usage\n\n"
        "Final usage notes.\n"
    )
    doc = Document(
        doc_id="guide",
        title="Guide",
        source_path="guide.md",
        section_path=["Guide"],
        text=markdown,
        content_hash=compute_content_hash(markdown),
    )

    chunks = chunk_documents([doc], strategy="structure", max_chars=220, overlap_chars=40)
    sections = [chunk.section for chunk in chunks]
    assert sections[0] == "Guide"
    assert "Guide > Setup > Python" in sections
    assert sections[-1] == "Guide > Usage"

    for chunk in chunks:
        assert len(chunk.text) <= 220
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text

    python_chunks = [chunk for chunk in chunks if chunk.section == "Guide > Setup > Python"]
    assert len(python_chunks) >= 2
    for prev_chunk, next_chunk in zip(python_chunks, python_chunks[1:]):
        overlap = prev_chunk.char_end - next_chunk.char_start
        assert overlap == 40
        assert prev_chunk.text[-overlap:] == next_chunk.text[:overlap]


def test_fixed_strategy_windows_and_invalid_overlap_rejected() -> None:
    """Verify fixed strategy splits windows with overlap and validates overlap_chars."""
    text = " ".join(f"Segment-{i:02d} alpha beta gamma." for i in range(25))
    doc = Document(
        doc_id="fixed_doc",
        title="Fixed Title",
        source_path="fixed_doc.md",
        section_path=["Fixed Title"],
        text=text,
        content_hash=compute_content_hash(text),
    )

    chunks = chunk_documents([doc], strategy="fixed", max_chars=120, overlap_chars=25)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert chunk.section == "Fixed Title"
        assert len(chunk.text) <= 120
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text

    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        overlap = prev_chunk.char_end - next_chunk.char_start
        assert overlap == 25
        assert prev_chunk.text[-overlap:] == next_chunk.text[:overlap]

    with pytest.raises(ValueError):
        subsplit_text("short", max_chars=100, overlap_chars=100)
    with pytest.raises(ValueError):
        chunk_documents([doc], strategy="fixed", max_chars=100, overlap_chars=120)
    with pytest.raises(ValueError):
        chunk_documents([], strategy="fixed", max_chars=100, overlap_chars=-1)
    with pytest.raises(ValueError):
        chunk_documents([], strategy="fixed", max_chars=0, overlap_chars=0)


def test_deduplicate_and_deterministic_chunk_ids() -> None:
    """Verify exact duplicate chunk removal and deterministic chunk_id generation."""
    shared_body = "# Shared\n\nRepeated paragraph for deduplication testing.\n"
    doc_a = Document(
        doc_id="doc_a",
        title="Shared",
        source_path="doc_a.md",
        section_path=["Shared"],
        text=shared_body,
        content_hash=compute_content_hash(shared_body),
    )
    doc_b = Document(
        doc_id="doc_b",
        title="Shared",
        source_path="doc_b.md",
        section_path=["Shared"],
        text=shared_body,
        content_hash=compute_content_hash(shared_body),
    )

    deduped = chunk_documents([doc_a, doc_b], deduplicate=True)
    assert len(deduped) == 1
    assert deduped[0].doc_id == "doc_a"

    deduped_again = chunk_documents([doc_a, doc_b], deduplicate=True)
    assert [c.chunk_id for c in deduped_again] == [c.chunk_id for c in deduped]

    with_dupes = chunk_documents([doc_a, doc_b], deduplicate=False)
    assert len(with_dupes) == 2
    assert with_dupes[0].chunk_id != with_dupes[1].chunk_id


def test_save_and_load_chunks_jsonl_round_trip(tmp_path: Path) -> None:
    """Verify save_chunks_jsonl and load_chunks_jsonl preserve Chunk objects in UTF-8."""
    text = "# Unicode — Café\n\nTesting café JSONL round-trip.\n"
    doc = Document(
        doc_id="unicode_doc",
        title="Unicode — Café",
        source_path="unicode_doc.md",
        section_path=["Unicode — Café"],
        text=text,
        content_hash=compute_content_hash(text),
    )
    chunks = chunk_documents([doc])
    jsonl_path = tmp_path / "nested" / "chunks.jsonl"

    written = save_chunks_jsonl(chunks, jsonl_path)
    assert written == len(chunks)
    assert jsonl_path.exists()

    restored = load_chunks_jsonl(jsonl_path)
    assert restored == chunks
