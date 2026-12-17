"""Markdown document loading, title extraction, and content hashing utilities."""

import hashlib
import re
from pathlib import Path

from rag.logging_utils import get_logger
from rag.schemas import Document

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_H1_RE = re.compile(r"^ {0,3}#\s+(.+?)\s*$")

_logger = get_logger(__name__)


def _update_fence_state(
    line: str,
    active_fence: tuple[str, int] | None,
) -> tuple[tuple[str, int] | None, bool]:
    """Track Markdown code fence transitions and report whether this line is a fence marker."""
    stripped = line.rstrip("\r\n")
    match = _FENCE_RE.match(stripped)
    if match is None:
        return active_fence, False

    marker, info = match.group(1), match.group(2)
    fence_char = marker[0]
    fence_len = len(marker)

    if active_fence is None:
        # CommonMark backtick fences cannot include backticks in the info string.
        if fence_char == "`" and "`" in info:
            return None, False
        return (fence_char, fence_len), True

    open_char, open_len = active_fence
    if fence_char == open_char and fence_len >= open_len and not info.strip():
        return None, True
    return active_fence, False


def compute_content_hash(text: str) -> str:
    """Return the hex SHA-256 digest of normalized UTF-8 text.

    Normalizes Windows line endings to LF and strips surrounding whitespace so
    identical documents or chunks hash consistently across platforms.
    """
    normalized = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_title(markdown_text: str, fallback: str) -> str:
    """Return the first Markdown H1 heading outside fenced code blocks, or fallback.

    Scans line by line while tracking fenced code blocks so shell or Python comments
    starting with `#` inside code samples are never mistaken for the document title.
    """
    active_fence: tuple[str, int] | None = None
    for line in markdown_text.replace("\r\n", "\n").splitlines():
        active_fence, is_fence_line = _update_fence_state(line, active_fence)
        if is_fence_line or active_fence is not None:
            continue
        match = _H1_RE.match(line)
        if match is not None:
            return match.group(1).strip()
    return fallback


def load_markdown_dir(raw_dir: Path) -> list[Document]:
    """Recursively load UTF-8 Markdown files from raw_dir into Document objects.

    Sorts files by POSIX relative path for deterministic ingestion, skips empty or
    whitespace-only files with a warning log, and normalizes line endings to LF.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Markdown source directory does not exist: {raw_dir}")

    md_files = sorted(
        (path for path in raw_dir.rglob("*.md") if path.is_file()),
        key=lambda path: path.relative_to(raw_dir).as_posix(),
    )

    documents: list[Document] = []
    for path in md_files:
        rel_path = path.relative_to(raw_dir)
        source_path = rel_path.as_posix()
        raw_text = path.read_bytes().decode("utf-8", errors="strict")
        normalized_text = raw_text.replace("\r\n", "\n")

        if not normalized_text.strip():
            _logger.warning(
                "Skipping empty or whitespace-only markdown file",
                extra={"fields": {"source_path": source_path}},
            )
            continue

        doc_id = rel_path.with_suffix("").as_posix().replace("/", "_")
        title = extract_title(normalized_text, fallback=doc_id)
        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                source_path=source_path,
                section_path=[title],
                text=normalized_text,
                content_hash=compute_content_hash(normalized_text),
            )
        )

    return documents
