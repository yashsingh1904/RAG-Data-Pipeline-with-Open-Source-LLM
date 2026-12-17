"""End-to-end RAG pipeline with retrieval gating, LLM generation, and citation checks."""

import time

from rag.llm.cache import DiskCache
from rag.llm.client import LLMTransport, call_llm
from rag.llm.throttle import TokenBucketThrottle
from rag.logging_utils import get_logger
from rag.pipeline.citations import verify_citations
from rag.pipeline.prompts import build_rag_messages
from rag.schemas import LLMResponse, QueryResponse
from rag.store.interfaces import Embedder, VectorStore

_logger = get_logger(__name__)


class RAGPipeline:
    """Orchestrates query embedding, vector search, two-stage refusal, and grounded generation.

    Rejects low-relevance queries deterministically before calling the LLM (Stage 1)
    and verifies LLM citations against retrieved chunks after generation (Stage 2).
    """

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        transport: LLMTransport,
        *,
        model: str = "openai/gpt-oss-20b",
        default_top_k: int = 5,
        refusal_threshold: float = 0.35,
        max_completion_tokens: int = 1024,
        cache: DiskCache | None = None,
        throttle: TokenBucketThrottle | None = None,
    ) -> None:
        """Store dependencies and retrieval/generation defaults for query answering."""
        self.embedder = embedder
        self.store = store
        self.transport = transport
        self.model = model
        self.default_top_k = default_top_k
        self.refusal_threshold = refusal_threshold
        self.max_completion_tokens = max_completion_tokens
        self.cache = cache
        self.throttle = throttle

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        use_cache: bool = False,
    ) -> QueryResponse:
        """Answer a user query using retrieved chunks or refuse when evidence is weak.

        Performs Stage 1 deterministic refusal when no retrieved chunk reaches
        ``refusal_threshold``, otherwise generates a structured ``LLMResponse``, checks
        citations with ``verify_citations``, and returns a telemetry-enriched ``QueryResponse``.
        """
        if not query.strip():
            raise ValueError("query must not be empty or whitespace-only")

        k = self.default_top_k if top_k is None else top_k
        if k <= 0:
            raise ValueError(f"top_k must be > 0, got {k}")

        t0 = time.perf_counter()
        query_vector = self.embedder.embed_query(query)
        retrieved = self.store.search(query_vector, top_k=k)
        max_score = max((item.score for item in retrieved), default=0.0)

        if not retrieved or max_score < self.refusal_threshold:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            _logger.info(
                "RAG query refused at retrieval gate",
                extra={
                    "fields": {
                        "query_len": len(query),
                        "retrieved_count": len(retrieved),
                        "max_score": round(max_score, 4),
                        "refused": True,
                        "valid_citations": 0,
                        "total_citations": 0,
                        "cache_hit": False,
                        "latency_ms": latency_ms,
                        "retries": 0,
                    }
                },
            )
            return QueryResponse(
                query=query,
                answer="",
                citations=[],
                refused=True,
                refusal_reason="No relevant context above retrieval threshold.",
                retrieved_chunks=retrieved,
                cache_hit=False,
                latency_ms=latency_ms,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0},
            )

        messages = build_rag_messages(query, retrieved)
        llm_resp, meta = call_llm(
            transport=self.transport,
            model=self.model,
            messages=messages,
            response_model=LLMResponse,
            max_completion_tokens=self.max_completion_tokens,
            temperature=0.0,
            use_cache=use_cache,
            cache=self.cache,
            throttle=self.throttle,
        )

        citation_check = verify_citations(llm_resp.citations, retrieved)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        _logger.info(
            "RAG query completed",
            extra={
                "fields": {
                    "query_len": len(query),
                    "retrieved_count": len(retrieved),
                    "max_score": round(max_score, 4),
                    "refused": llm_resp.refused,
                    "valid_citations": citation_check.valid_citations,
                    "total_citations": citation_check.total_citations,
                    "cache_hit": meta.cache_hit,
                    "latency_ms": latency_ms,
                    "retries": meta.retries,
                }
            },
        )

        return QueryResponse(
            query=query,
            answer=llm_resp.answer,
            citations=llm_resp.citations,
            refused=llm_resp.refused,
            refusal_reason=llm_resp.refusal_reason,
            retrieved_chunks=retrieved,
            cache_hit=meta.cache_hit,
            latency_ms=latency_ms,
            token_usage={
                "prompt_tokens": meta.prompt_tokens,
                "completion_tokens": meta.completion_tokens,
            },
        )
