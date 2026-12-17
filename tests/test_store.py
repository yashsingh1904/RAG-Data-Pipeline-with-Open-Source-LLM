"""Offline unit tests for Embedder and QdrantLocalStore without network or model downloads."""

import math
import uuid
from pathlib import Path

import pytest

from rag.schemas import Chunk, make_chunk_id
from rag.store.embedder import FastEmbedder
from rag.store.interfaces import Embedder, VectorStore
from rag.store.qdrant_store import QdrantLocalStore, chunk_id_to_uuid


class _FakeDeterministicEmbedder:
    """In-memory deterministic 4-D embedder for offline vector store tests."""

    @property
    def dimension(self) -> int:
        """Return fixed 4-dimensional vector size."""
        return 4

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Map keyword cues in texts into normalized 4-D vectors."""
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        """Convert a query string into a unit-norm 4-D vector based on keyword presence."""
        lower = query.lower()
        raw = [
            1.0 if "qdrant" in lower else 0.1,
            1.0 if "chunk" in lower else 0.1,
            1.0 if "pydantic" in lower else 0.1,
            1.0 if "groq" in lower else 0.1,
        ]
        norm = math.sqrt(sum(val * val for val in raw))
        return [val / norm for val in raw]


def _make_sample_chunk(doc_id: str, index: int, text: str) -> Chunk:
    """Construct a sample Chunk with deterministic ID for testing."""
    return Chunk(
        chunk_id=make_chunk_id(doc_id, "Section", index),
        doc_id=doc_id,
        title="Sample Doc",
        section="Section",
        text=text,
        char_start=0,
        char_end=len(text),
    )


def test_chunk_id_to_uuid_deterministic_and_valid() -> None:
    """Verify chunk_id_to_uuid returns stable valid UUID strings."""
    cid = make_chunk_id("doc-1", "Intro", 0)
    first = chunk_id_to_uuid(cid)
    second = chunk_id_to_uuid(cid)

    assert first == second
    parsed = uuid.UUID(first)
    assert str(parsed) == first
    assert chunk_id_to_uuid(make_chunk_id("doc-2", "Intro", 0)) != first


def test_fastembedder_lazy_init_and_empty_texts() -> None:
    """Verify FastEmbedder implements Embedder, defers model loading, and handles empty input."""
    embedder = FastEmbedder()
    assert isinstance(embedder, Embedder)
    assert embedder.dimension == 384
    assert embedder.embed_texts([]) == []
    assert embedder._client is None


def test_qdrant_memory_upsert_count_and_search() -> None:
    """Verify QdrantLocalStore upserts chunks, counts points, and ranks search hits."""
    embedder = _FakeDeterministicEmbedder()
    assert isinstance(embedder, Embedder)

    chunks = [
        _make_sample_chunk("doc-1", 0, "Qdrant stores vector embeddings locally."),
        _make_sample_chunk("doc-2", 0, "Pydantic validates structured schemas."),
        _make_sample_chunk("doc-3", 0, "Chunk splitting tracks heading paths."),
    ]
    vectors = embedder.embed_texts([chunk.text for chunk in chunks])

    with QdrantLocalStore(":memory:", vector_size=embedder.dimension) as store:
        assert isinstance(store, VectorStore)
        upserted = store.upsert(chunks, vectors)
        assert upserted == 3
        assert store.count() == 3

        results = store.search(embedder.embed_query("How does Qdrant work?"), top_k=2)
        assert len(results) == 2
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert results[0].chunk == chunks[0]
        assert results[0].score >= results[1].score


def test_qdrant_upsert_idempotent_and_batched() -> None:
    """Verify re-upserting is idempotent and handles more than 128 chunks cleanly."""
    embedder = _FakeDeterministicEmbedder()
    chunks = [
        _make_sample_chunk("batch-doc", idx, f"Chunk number {idx} with chunk text.")
        for idx in range(135)
    ]
    vectors = embedder.embed_texts([chunk.text for chunk in chunks])

    with QdrantLocalStore(":memory:", vector_size=embedder.dimension) as store:
        assert store.upsert(chunks, vectors) == 135
        assert store.count() == 135

        assert store.upsert(chunks, vectors) == 135
        assert store.count() == 135


def test_qdrant_upsert_mismatched_lengths_raises() -> None:
    """Verify upsert raises ValueError when chunk and vector counts differ."""
    chunk = _make_sample_chunk("doc-1", 0, "Sample text")
    with QdrantLocalStore(":memory:", vector_size=4) as store:
        assert store.upsert([], []) == 0
        with pytest.raises(ValueError):
            store.upsert([chunk], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])


def test_qdrant_recreate_clears_existing_collection(tmp_path: Path) -> None:
    """Verify recreate=True deletes and recreates an existing on-disk collection."""
    qdrant_dir = tmp_path / "qdrant"
    embedder = _FakeDeterministicEmbedder()
    chunks = [
        _make_sample_chunk("doc-1", 0, "Qdrant vector store"),
        _make_sample_chunk("doc-2", 0, "Pydantic schema"),
    ]
    vectors = embedder.embed_texts([chunk.text for chunk in chunks])

    with QdrantLocalStore(qdrant_dir, vector_size=4) as store:
        store.upsert(chunks, vectors)
        assert store.count() == 2

    with QdrantLocalStore(qdrant_dir, vector_size=4, recreate=True) as store:
        assert store.count() == 0


def test_qdrant_context_manager_closes_cleanly() -> None:
    """Verify QdrantLocalStore enters and exits a context manager without error."""
    with QdrantLocalStore(":memory:", vector_size=4) as store:
        assert store.count() == 0
