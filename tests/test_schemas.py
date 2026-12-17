"""Offline unit tests for Module 0 configuration, schemas, and JSON logging."""

import io
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from rag.config import Settings, get_settings
from rag.logging_utils import JsonFormatter, get_logger
from rag.schemas import (
    Chunk,
    Citation,
    Document,
    LLMResponse,
    QueryResponse,
    RetrievedChunk,
    make_chunk_id,
)

ENV_VARS_TO_CLEAR = (
    "GROQ_API_KEY",
    "GENERATOR_MODEL",
    "JUDGE_MODEL",
    "QDRANT_PATH",
    "EMBEDDING_MODEL",
    "TOP_K",
    "REFUSAL_THRESHOLD",
)


def test_make_chunk_id_deterministic_and_sensitive_to_inputs() -> None:
    """Verify make_chunk_id produces stable 16-char hex IDs that vary per input."""
    base_id = make_chunk_id("doc-1", "intro", 0)
    assert len(base_id) == 16
    assert re.fullmatch(r"[0-9a-f]{16}", base_id) is not None
    assert base_id == make_chunk_id("doc-1", "intro", 0)

    assert make_chunk_id("doc-2", "intro", 0) != base_id
    assert make_chunk_id("doc-1", "overview", 0) != base_id
    assert make_chunk_id("doc-1", "intro", 1) != base_id


def test_settings_defaults_without_env_file(monkeypatch, tmp_path: Path) -> None:
    """Verify Settings loads expected defaults even when no .env file exists."""
    monkeypatch.chdir(tmp_path)
    for key in ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(key, raising=False)

    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.groq_api_key.get_secret_value() == ""
    assert settings.generator_model == "openai/gpt-oss-20b"
    assert settings.judge_model == "openai/gpt-oss-120b"
    assert settings.qdrant_path == Path("data/qdrant")
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.top_k == 5
    assert settings.refusal_threshold == 0.35


def test_settings_masks_groq_api_key(monkeypatch, tmp_path: Path) -> None:
    """Verify groq_api_key masks the raw secret in string and repr representations."""
    monkeypatch.chdir(tmp_path)
    dummy_secret = "gsk_dummy_secret_value_for_tests"
    monkeypatch.setenv("GROQ_API_KEY", dummy_secret)

    settings = get_settings()
    assert dummy_secret not in str(settings.groq_api_key)
    assert dummy_secret not in repr(settings.groq_api_key)
    assert dummy_secret not in repr(settings)
    assert settings.groq_api_key.get_secret_value() == dummy_secret


def test_document_json_round_trip() -> None:
    """Verify Document survives Pydantic v2 JSON serialization and validation."""
    doc = Document(
        doc_id="doc-1",
        title="System Guide",
        source_path="docs/guide.md",
        section_path=["System Guide", "Architecture"],
        text="Vectors are stored locally in Qdrant.",
        content_hash="abcdef0123456789",
    )
    restored = Document.model_validate_json(doc.model_dump_json())
    assert restored == doc


def test_chunk_json_round_trip() -> None:
    """Verify Chunk survives Pydantic v2 JSON serialization and validation."""
    chunk = Chunk(
        chunk_id=make_chunk_id("doc-1", "Architecture", 0),
        doc_id="doc-1",
        title="System Guide",
        section="Architecture",
        text="Vectors are stored locally in Qdrant.",
        char_start=0,
        char_end=38,
    )
    payload = chunk.model_dump_json()
    restored = Chunk.model_validate_json(payload)
    assert restored == chunk


def test_llm_response_json_round_trip() -> None:
    """Verify LLMResponse round-trips both grounded answers and explicit refusals."""
    grounded = LLMResponse(
        refused=False,
        answer="Qdrant stores the vector index locally.",
        citations=[Citation(chunk_id="0123456789abcdef", quote="Vectors are stored locally in Qdrant.")],
    )
    assert LLMResponse.model_validate_json(grounded.model_dump_json()) == grounded

    refused = LLMResponse(
        refused=True,
        refusal_reason="Insufficient evidence in retrieved chunks.",
        answer="I cannot answer this from the provided documents.",
    )
    assert LLMResponse.model_validate_json(refused.model_dump_json()) == refused


def test_query_response_json_round_trip() -> None:
    """Verify QueryResponse preserves nested chunks, citations, and telemetry on round-trip."""
    chunk = Chunk(
        chunk_id=make_chunk_id("doc-2", "Setup", 1),
        doc_id="doc-2",
        title="Deployment Notes",
        section="Setup",
        text="Use uv sync to create the virtual environment.",
        char_start=12,
        char_end=58,
    )
    response = QueryResponse(
        query="How do I set up the environment?",
        answer="Run uv sync to initialize the virtual environment.",
        citations=[Citation(chunk_id=chunk.chunk_id, quote="Use uv sync to create the virtual environment.")],
        refused=False,
        retrieved_chunks=[RetrievedChunk(chunk=chunk, score=0.91, rank=1)],
        cache_hit=True,
        latency_ms=14.25,
        token_usage={"prompt_tokens": 120, "completion_tokens": 18},
    )
    restored = QueryResponse.model_validate_json(response.model_dump_json())
    assert restored == response


def test_json_formatter_outputs_single_line_json_with_fields() -> None:
    """Verify JsonFormatter outputs single-line UTF-8 JSON with timestamp, level, message, and fields."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())

    logger = logging.getLogger("rag.test.formatter")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.propagate = False

    try:
        logger.info("Indexed chunks — café", extra={"fields": {"doc_id": "doc-1", "count": 3}})
    finally:
        logger.handlers.clear()

    raw_output = stream.getvalue().rstrip("\r\n")
    assert "\n" not in raw_output

    parsed = json.loads(raw_output)
    parsed_time = datetime.fromisoformat(parsed["timestamp"])
    assert parsed_time.tzinfo == timezone.utc
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "rag.test.formatter"
    assert parsed["message"] == "Indexed chunks — café"
    assert parsed["doc_id"] == "doc-1"
    assert parsed["count"] == 3


def test_get_logger_avoids_duplicate_handlers() -> None:
    """Verify repeated get_logger calls reuse a single JsonFormatter handler."""
    logger_name = "rag.test.dedup_handlers"
    logger = get_logger(logger_name, level=logging.DEBUG)
    try:
        assert len(logger.handlers) == 1
        assert isinstance(logger.handlers[0].formatter, JsonFormatter)

        logger_again = get_logger(logger_name, level=logging.INFO)
        assert logger_again is logger
        assert len(logger_again.handlers) == 1
        assert logger_again.level == logging.INFO
    finally:
        logger.handlers.clear()
