"""Shared Pydantic v2 data schemas and deterministic ID helpers for the RAG pipeline."""

import hashlib

from pydantic import BaseModel, Field


def make_chunk_id(doc_id: str, section: str, index: int) -> str:
    """Return a deterministic 16-character hex ID for a document chunk.

    Hashes the document ID, section name, and chunk index with SHA-256 so repeated
    ingestion runs produce stable IDs for deduplication and citation lookup.
    """
    raw = f"{doc_id}::{section}::{index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class Document(BaseModel):
    """Normalized source document extracted before chunking.

    Captures source location, section hierarchy, text body, and a content hash
    used to track provenance across ingestion runs.
    """

    doc_id: str
    title: str
    source_path: str
    section_path: list[str]
    text: str
    content_hash: str


class Chunk(BaseModel):
    """Indexable text segment sliced from a Document with character offsets.

    Stores the metadata and span boundaries needed for vector indexing and
    traceable inline citations.
    """

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    char_start: int
    char_end: int


class RetrievedChunk(BaseModel):
    """A Chunk paired with its retrieval similarity score and 1-based rank.

    Represents search results passed to gating, prompting, and final API responses.
    """

    chunk: Chunk
    score: float
    rank: int


class Citation(BaseModel):
    """Reference linking a generated claim back to a specific retrieved chunk.

    Records the chunk identifier and supporting quote so answers remain verifiable.
    """

    chunk_id: str
    quote: str


class LLMResponse(BaseModel):
    """Structured answer payload returned by the generation stage.

    Models both grounded answers with citations and explicit refusals when evidence
    is insufficient.
    """

    refused: bool
    refusal_reason: str | None = None
    answer: str
    citations: list[Citation] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """End-to-end RAG query output including answer, citations, retrieval, and metrics.

    Combines the user-facing response with retrieved context, cache status, latency,
    and token accounting for observability and evaluation.
    """

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool
    refusal_reason: str | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    cache_hit: bool = False
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
