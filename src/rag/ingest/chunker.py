"""Structure-aware and fixed-window Markdown chunking with deduplication and JSONL I/O."""

import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

from rag.ingest.loader import _update_fence_state, compute_content_hash
from rag.schemas import Chunk, Document, make_chunk_id

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*$")


def _validate_window_params(max_chars: int, overlap_chars: int) -> None:
    """Validate chunk window size and overlap bounds before splitting text."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError(
            "overlap_chars must satisfy 0 <= overlap_chars < max_chars, "
            f"got overlap_chars={overlap_chars}, max_chars={max_chars}"
        )


def _iter_lines_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split text on LF boundaries while keeping exact character offsets."""
    lines: list[tuple[str, int, int]] = []
    start = 0
    length = len(text)
    while start < length:
        nl_idx = text.find("\n", start)
        end = length if nl_idx == -1 else nl_idx + 1
        lines.append((text[start:end], start, end))
        start = end
    return lines


def _trim_section_span(
    text: str,
    start: int,
    end: int,
) -> tuple[str, int, int] | None:
    """Trim leading blank lines and trailing whitespace while preserving exact offsets."""
    raw = text[start:end]
    if not raw.strip():
        return None
    lead_trim = len(raw) - len(raw.lstrip("\r\n"))
    trail_trim = len(raw) - len(raw.rstrip())
    adj_start = start + lead_trim
    adj_end = end - trail_trim
    return text[adj_start:adj_end], adj_start, adj_end


def split_markdown_sections(
    text: str,
    default_section: str,
) -> list[tuple[str, str, int, int]]:
    """Split Markdown text into heading-labeled sections with exact character offsets.

    Tracks `#` through `######` headings outside fenced code blocks (` ``` ` or `~~~`)
    so `#` comments in code samples stay intact, formatting each section label as
    `" > ".join(heading_stack)` or `default_section` before the first heading.
    """
    if not text.strip():
        return []

    sections: list[tuple[str, str, int, int]] = []
    heading_stack: list[tuple[int, str]] = []
    current_label = default_section
    current_start = 0
    active_fence: tuple[str, int] | None = None

    for line, line_start, _line_end in _iter_lines_with_offsets(text):
        active_fence, is_fence_line = _update_fence_state(line, active_fence)
        if not is_fence_line and active_fence is None:
            match = _HEADING_RE.match(line.rstrip("\r\n"))
            if match is not None:
                trimmed = _trim_section_span(text, current_start, line_start)
                if trimmed is not None:
                    sec_text, sec_start, sec_end = trimmed
                    sections.append((current_label, sec_text, sec_start, sec_end))

                level = len(match.group(1))
                heading_title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_title))

                current_label = " > ".join(title for _, title in heading_stack)
                current_start = line_start

    trimmed = _trim_section_span(text, current_start, len(text))
    if trimmed is not None:
        sec_text, sec_start, sec_end = trimmed
        sections.append((current_label, sec_text, sec_start, sec_end))

    return sections


def _choose_split_end(text: str, start: int, limit: int, min_end: int) -> int:
    """Pick a paragraph or line break near limit without stalling forward progress."""
    if limit + 1 < len(text) and text[limit : limit + 2] == "\n\n":
        return limit

    para_idx = text.rfind("\n\n", max(start, min_end - 2), limit)
    if para_idx != -1 and para_idx + 2 >= min_end:
        return para_idx + 2

    if limit < len(text) and text[limit] == "\n":
        return limit

    line_idx = text.rfind("\n", max(start, min_end - 1), limit)
    if line_idx != -1 and line_idx + 1 >= min_end:
        return line_idx + 1

    end = limit
    if end > min_end and end < len(text) and text[end - 1] == "\r" and text[end] == "\n":
        end -= 1
    return end


def subsplit_text(
    text: str,
    max_chars: int,
    overlap_chars: int,
    base_offset: int = 0,
) -> list[tuple[str, int, int]]:
    """Split text into overlapping windows up to max_chars with base-relative offsets.

    Prefers paragraph (`\\n\\n`) and line (`\\n`) boundaries when possible to avoid
    cutting sentences or code lines mid-line unless a single line exceeds max_chars.
    """
    _validate_window_params(max_chars, overlap_chars)

    if len(text) <= max_chars:
        return [(text, base_offset, base_offset + len(text))]

    windows: list[tuple[str, int, int]] = []
    start = 0
    total_len = len(text)

    while start < total_len:
        limit = min(start + max_chars, total_len)
        if limit == total_len:
            windows.append((text[start:total_len], base_offset + start, base_offset + total_len))
            break

        # Require enough forward progress so the next overlapped start always advances.
        min_end = max(start + overlap_chars + 1, start + max_chars // 3)
        min_end = min(min_end, limit)
        end = _choose_split_end(text, start, limit, min_end)
        windows.append((text[start:end], base_offset + start, base_offset + end))

        next_start = max(end - overlap_chars, start + 1)
        if next_start >= total_len:
            break
        start = next_start

    return windows


def chunk_documents(
    docs: list[Document],
    strategy: Literal["structure", "fixed"] = "structure",
    max_chars: int = 1600,
    overlap_chars: int = 200,
    deduplicate: bool = True,
) -> list[Chunk]:
    """Convert Document objects into Chunk objects using structure or fixed chunking.

    Produces deterministic chunk IDs, omits whitespace-only chunks, and optionally
    deduplicates exact chunk content hashes while keeping the first occurrence.
    """
    if strategy not in ("structure", "fixed"):
        raise ValueError(f"Unsupported chunking strategy: {strategy!r}")
    _validate_window_params(max_chars, overlap_chars)

    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()

    for doc in docs:
        if strategy == "structure":
            sections = split_markdown_sections(doc.text, default_section=doc.title)
        else:
            sections = [(doc.title, doc.text, 0, len(doc.text))]

        section_indices: dict[str, int] = defaultdict(int)
        for section_label, section_text, sec_start, _sec_end in sections:
            pieces = subsplit_text(
                section_text,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                base_offset=sec_start,
            )
            for piece_text, char_start, char_end in pieces:
                if not piece_text.strip():
                    continue

                index = section_indices[section_label]
                section_indices[section_label] += 1

                if deduplicate:
                    content_hash = compute_content_hash(piece_text)
                    if content_hash in seen_hashes:
                        continue
                    seen_hashes.add(content_hash)

                chunks.append(
                    Chunk(
                        chunk_id=make_chunk_id(doc.doc_id, section_label, index),
                        doc_id=doc.doc_id,
                        title=doc.title,
                        section=section_label,
                        text=piece_text,
                        char_start=char_start,
                        char_end=char_end,
                    )
                )

    return chunks


def save_chunks_jsonl(chunks: list[Chunk], output_path: Path) -> int:
    """Write Chunk objects to a UTF-8 JSONL file, creating parent directories if needed.

    Returns the total number of chunks written so callers can verify output counts.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    return len(chunks)


def load_chunks_jsonl(input_path: Path) -> list[Chunk]:
    """Read Chunk objects back from a UTF-8 JSONL file produced by save_chunks_jsonl."""
    chunks: list[Chunk] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                chunks.append(Chunk.model_validate_json(stripped))
    return chunks
