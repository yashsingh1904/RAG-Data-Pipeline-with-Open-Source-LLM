"""Deterministic citation verification against retrieved chunk texts."""

import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, Field

from rag.schemas import Citation, RetrievedChunk

_WHITESPACE_RE = re.compile(r"\s+")


class CitationIssue(BaseModel):
    """Describes a single invalid or ungrounded citation found during verification."""

    chunk_id: str
    quote: str
    reason: Literal["unknown_chunk_id", "empty_quote", "quote_not_found"]


class CitationCheckResult(BaseModel):
    """Summary of deterministic citation verification across all returned citations."""

    total_citations: int
    valid_citations: int
    all_valid: bool
    issues: list[CitationIssue] = Field(default_factory=list)


def normalize_text(text: str) -> str:
    """Lowercase text, collapse whitespace runs to single spaces, and strip ends.

    Used before exact substring and fuzzy quote comparisons so formatting
    differences like line wraps or extra spaces do not cause false negatives.
    """
    return _WHITESPACE_RE.sub(" ", text.lower()).strip()


def quote_matches_chunk(
    quote: str,
    chunk_text: str,
    fuzzy_threshold: float = 0.90,
) -> bool:
    """Return True if quote appears verbatim or within fuzzy_threshold in chunk_text.

    Checks normalized exact substring containment first and falls back to sliding
    token/character windows with SequenceMatcher so long chunks do not dilute matches.
    """
    if not 0.0 <= fuzzy_threshold <= 1.0:
        raise ValueError(f"fuzzy_threshold must be between 0.0 and 1.0, got {fuzzy_threshold}")

    norm_quote = normalize_text(quote)
    norm_chunk = normalize_text(chunk_text)
    if not norm_quote or not norm_chunk:
        return False

    if norm_quote in norm_chunk:
        return True

    quote_tokens = norm_quote.split()
    chunk_tokens = norm_chunk.split()
    quote_len = len(norm_quote)

    if len(chunk_tokens) <= len(quote_tokens):
        if SequenceMatcher(None, norm_quote, norm_chunk).ratio() >= fuzzy_threshold:
            return True
        if len(norm_chunk) > quote_len:
            for start in range(len(norm_chunk) - quote_len + 1):
                candidate = norm_chunk[start : start + quote_len]
                if SequenceMatcher(None, norm_quote, candidate).ratio() >= fuzzy_threshold:
                    return True
        return False

    min_win = max(1, len(quote_tokens) - 2)
    max_win = min(len(chunk_tokens), len(quote_tokens) + 2)
    for win_size in range(min_win, max_win + 1):
        for start in range(len(chunk_tokens) - win_size + 1):
            candidate = " ".join(chunk_tokens[start : start + win_size])
            cand_len = len(candidate)
            # SequenceMatcher ratio is bounded by 2 * min(len_a, len_b) / (len_a + len_b).
            if (2.0 * min(quote_len, cand_len) / (quote_len + cand_len)) < fuzzy_threshold:
                continue
            if SequenceMatcher(None, norm_quote, candidate).ratio() >= fuzzy_threshold:
                return True

    return False


def verify_citations(
    citations: list[Citation],
    retrieved: list[RetrievedChunk],
    fuzzy_threshold: float = 0.90,
) -> CitationCheckResult:
    """Verify each citation references a retrieved chunk ID and contains a matching quote.

    Returns counts and detailed CitationIssue entries for hallucinated chunk IDs,
    empty quotes, or quotes that cannot be matched against the cited chunk text.
    """
    chunk_map = {item.chunk.chunk_id: item.chunk.text for item in retrieved}
    issues: list[CitationIssue] = []

    for citation in citations:
        chunk_text = chunk_map.get(citation.chunk_id)
        if chunk_text is None:
            issues.append(
                CitationIssue(
                    chunk_id=citation.chunk_id,
                    quote=citation.quote,
                    reason="unknown_chunk_id",
                )
            )
        elif not citation.quote.strip():
            issues.append(
                CitationIssue(
                    chunk_id=citation.chunk_id,
                    quote=citation.quote,
                    reason="empty_quote",
                )
            )
        elif not quote_matches_chunk(
            citation.quote,
            chunk_text,
            fuzzy_threshold=fuzzy_threshold,
        ):
            issues.append(
                CitationIssue(
                    chunk_id=citation.chunk_id,
                    quote=citation.quote,
                    reason="quote_not_found",
                )
            )

    total = len(citations)
    valid = total - len(issues)
    return CitationCheckResult(
        total_citations=total,
        valid_citations=valid,
        all_valid=(len(issues) == 0),
        issues=issues,
    )
