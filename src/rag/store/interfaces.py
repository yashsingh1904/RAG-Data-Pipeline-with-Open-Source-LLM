"""Swappable protocol interfaces for text embedders and vector stores."""

from typing import Protocol, runtime_checkable

from rag.schemas import Chunk, RetrievedChunk


@runtime_checkable
class Embedder(Protocol):
    """Protocol for text embedding models used during indexing and query retrieval.

    Allows production FastEmbed implementations and deterministic offline fakes to
    be swapped without coupling ingestion or search logic to one library.
    """

    @property
    def dimension(self) -> int:
        """Return the fixed output vector dimension produced by this embedder."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document or chunk strings into dense float vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user query string into a dense float vector."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    """Protocol for vector database backends storing and searching Chunk embeddings.

    Keeps indexing, retrieval, and testing independent of the underlying storage engine.
    """

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Insert or update chunks with their embedding vectors and return the upsert count."""
        ...

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks ranked by descending similarity score."""
        ...

    def count(self) -> int:
        """Return the total number of stored chunk points in the collection."""
        ...

    def close(self) -> None:
        """Release any open file handles or client resources held by the store."""
        ...
