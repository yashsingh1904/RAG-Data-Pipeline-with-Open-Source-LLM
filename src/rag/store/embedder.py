"""Lazy local CPU text embedder backed by fastembed."""

from pathlib import Path

from fastembed import TextEmbedding

_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
_DEFAULT_DIMENSION = 384


class FastEmbedder:
    """CPU-friendly local embedder wrapping fastembed.TextEmbedding with lazy loading.

    Deferring model initialization until the first embedding call avoids downloading
    or loading ONNX weights when modules are simply imported or inspected in tests.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        cache_dir: Path | None = None,
    ) -> None:
        """Store embedding model configuration without loading weights immediately."""
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._client: TextEmbedding | None = None
        self._dimension: int | None = None

    @property
    def _model(self) -> TextEmbedding:
        """Return the initialized TextEmbedding client, creating it on first use."""
        if self._client is None:
            self._client = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
            )
        return self._client

    @property
    def dimension(self) -> int:
        """Return the embedding dimension for the configured model.

        Uses the known 384 dimension for BAAI/bge-small-en-v1.5 without loading weights,
        and measures a probe query once for any other model name.
        """
        if self._dimension is None:
            if self.model_name == _DEFAULT_MODEL:
                self._dimension = _DEFAULT_DIMENSION
            else:
                self._dimension = len(self.embed_query("test"))
        return self._dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text strings into dense float vectors."""
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into a dense float vector."""
        return self.embed_texts([query])[0]
