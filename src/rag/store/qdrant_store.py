"""Local Qdrant vector store wrapper supporting embedded disk and in-memory modes."""

import uuid
from pathlib import Path
from typing import Any, Literal

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag.schemas import Chunk, RetrievedChunk

_UPSERT_BATCH_SIZE = 128


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Convert a 16-char hex chunk_id into a deterministic UUIDv5 string for Qdrant.

    Qdrant requires point IDs to be UUIDs or unsigned 64-bit integers, so hashing the
    chunk_id in the URL namespace keeps point IDs stable and idempotent across runs.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantLocalStore:
    """Vector store backed by embedded Qdrant on disk or in-memory for testing.

    Manages collection initialization, batched idempotent upserts, cosine similarity
    search, exact point counting, and clean resource shutdown on Windows.
    """

    def __init__(
        self,
        path: Path | Literal[":memory:"],
        collection_name: str = "rag_chunks",
        vector_size: int = 384,
        recreate: bool = False,
    ) -> None:
        """Open a Qdrant client and ensure the target cosine collection exists."""
        self.path = path
        self.collection_name = collection_name
        self.vector_size = vector_size

        if path == ":memory:":
            self._client = QdrantClient(":memory:")
        else:
            storage_path = Path(path)
            storage_path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(storage_path))

        try:
            exists = self._client.collection_exists(self.collection_name)
            if recreate and exists:
                self._close_local_collection()
                self._client.delete_collection(self.collection_name)
                exists = False
            if not exists:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE,
                    ),
                )
        except Exception:
            self.close()
            raise

    def _close_local_collection(self) -> None:
        """Close the local SQLite handle before deletion so Windows removes old data files."""
        local_client = getattr(self._client, "_client", None)
        collections = getattr(local_client, "collections", None)
        if isinstance(collections, dict):
            collection = collections.get(self.collection_name)
            if collection is not None and hasattr(collection, "close"):
                collection.close()

    def __enter__(self) -> "QdrantLocalStore":
        """Enter context manager and return this vector store instance."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Close the Qdrant client when leaving a with-block to release file locks."""
        self.close()

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Upsert chunk payloads and vectors into Qdrant in batches of 128.

        Raises ValueError if chunks and vectors differ in length, and returns 0 when
        given empty lists.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks and vectors must have the same length: "
                f"{len(chunks)} != {len(vectors)}"
            )
        if not chunks:
            return 0

        for start in range(0, len(chunks), _UPSERT_BATCH_SIZE):
            batch_chunks = chunks[start : start + _UPSERT_BATCH_SIZE]
            batch_vectors = vectors[start : start + _UPSERT_BATCH_SIZE]
            points = [
                PointStruct(
                    id=chunk_id_to_uuid(chunk.chunk_id),
                    vector=vector,
                    payload=chunk.model_dump(),
                )
                for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
            ]
            self._client.upsert(collection_name=self.collection_name, points=points)

        return len(chunks)

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        """Query Qdrant for the top_k nearest chunks and return 1-based Ranked results."""
        if top_k <= 0:
            return []

        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            with_payload=True,
            limit=top_k,
        )
        return [
            RetrievedChunk(
                chunk=Chunk.model_validate(point.payload),
                score=float(point.score),
                rank=idx,
            )
            for idx, point in enumerate(response.points, start=1)
        ]

    def count(self) -> int:
        """Return the exact number of stored chunk points in the collection."""
        return self._client.count(collection_name=self.collection_name, exact=True).count

    def close(self) -> None:
        """Close the underlying Qdrant client to release disk locks cleanly."""
        self._client.close()
